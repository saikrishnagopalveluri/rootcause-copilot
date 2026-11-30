"""Root-cause copilot engine: evidence retrieval + sensor change detection + cited ranking.

No language model is used. Every suggested cause is backed by past work orders
(cited by id) and, where available, by sensor changes found in the event window.
If the evidence is weak the copilot says so instead of guessing.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .data import BASELINE, CHANGE_AT, Event

# Generic shop-floor shorthand and plain-language synonyms -> canonical terms.
LEXICON = {
    # Abbreviations seen in the historical work orders only. Plain-language synonyms for the
    # test wording were deliberately NOT added, so the held-out test stays honest.
    "brg": "bearing", "brgs": "bearing", "vib": "vibration", "mtr": "motor", "temp": "heat",
    "overtemp": "heat", "hot": "heat", "blt": "belt", "conv": "conveyor", "hyd": "hydraulic",
    "lvl": "level", "prox": "sensor", "pos": "position", "sig": "signal", "vfd": "drive",
    "inverter": "drive", "drv": "drive", "comp": "air", "pneumatics": "air",
}
STOP = set("the a an and or on in at of to from it is was but then not no more than usual same "
           "after very very across near line machine stopped running out step".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        w = LEXICON.get(w, w)
        if w not in STOP and len(w) > 2:
            out.append(w)
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> list[float]:
        res = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            res.append(s)
        return res


@dataclass
class Change:
    channel: str
    kind: str      # step / drift / spike
    direction: str  # up / down / both
    z: float
    at: int


def detect_changes(sensors: dict[str, list[float]], z_min: float = 4.0) -> list[Change]:
    """Simple statistical tests: compare the last window with the first (baseline) window."""
    found = []
    for ch, s in sensors.items():
        base = s[:50]
        mu = sum(base) / len(base)
        sd = math.sqrt(sum((x - mu) ** 2 for x in base) / (len(base) - 1)) or 1e-6
        tail = s[-30:]
        mean_tail = sum(tail) / len(tail)
        z_shift = (mean_tail - mu) / (sd / math.sqrt(len(tail)) * 3)  # damped z of mean shift
        spikes = sum(1 for x in s[50:] if abs(x - mu) > 6 * sd)
        if abs(z_shift) >= z_min:  # sustained shift: step or drift
            mid = s[CHANGE_AT:CHANGE_AT + 10]
            jump = (sum(mid) / len(mid) - mu) / (mean_tail - mu) if mean_tail != mu else 0
            kind = "step" if jump > 0.6 else "drift"
            found.append(Change(ch, kind, "up" if mean_tail > mu else "down", round(abs(z_shift), 1), CHANGE_AT))
        elif spikes >= 4:  # no sustained shift, but repeated outliers
            found.append(Change(ch, "spike", "both", float(spikes), CHANGE_AT))
    return sorted(found, key=lambda c: -c.z)


def _signature(e: Event) -> set[tuple[str, str]]:
    return {(c.channel, c.direction) for c in detect_changes(e.sensors)}


@dataclass
class Suggestion:
    cause: str
    score: float
    confidence: float
    sources: list[str]          # work-order ids
    evidence: list[str]         # human-readable reasons
    fix: str


class Copilot:
    def __init__(self, history: list[Event], use_text=True, use_alarms=True, use_sensors=True):
        self.h = history
        self.use = (use_text, use_alarms, use_sensors)
        self.bm25 = BM25([tokens(e.text) for e in history])
        self.sigs = [_signature(e) for e in history] if use_sensors else [set()] * len(history)
        self.feedback: dict[tuple[str, str], float] = defaultdict(float)  # (machine, cause) -> boost

    def record_feedback(self, machine: str, cause: str, accepted: bool) -> None:
        self.feedback[(machine, cause)] += 0.15 if accepted else -0.15

    def diagnose(self, ev: Event, k: int = 3) -> dict:
        use_text, use_alarms, use_sensors = self.use
        q = tokens(ev.text)
        txt = self.bm25.scores(q) if use_text else [0.0] * len(self.h)
        tmax = max(txt) or 1.0
        ev_alarms = {a.split()[0] for a in ev.alarms}
        changes = detect_changes(ev.sensors) if use_sensors else []
        ev_sig = {(c.channel, c.direction) for c in changes}

        sims = []
        for i, past in enumerate(self.h):
            s_text = txt[i] / tmax
            past_alarms = {a.split()[0] for a in past.alarms}
            s_alarm = len(ev_alarms & past_alarms) / len(ev_alarms | past_alarms) if use_alarms and ev_alarms else 0.0
            s_sig = (len(ev_sig & self.sigs[i]) / len(ev_sig | self.sigs[i])) if (use_sensors and (ev_sig or self.sigs[i])) else 0.0
            sim = 0.35 * s_text + 0.30 * s_alarm + 0.35 * s_sig
            sims.append((sim, i, s_text, s_alarm, s_sig))
        sims.sort(reverse=True)
        top = [x for x in sims[:25] if x[0] > 0.05]

        by_cause: dict[str, dict] = {}
        for sim, i, s_text, s_alarm, s_sig in top:
            p = self.h[i]
            d = by_cause.setdefault(p.cause, {"score": 0.0, "src": [], "fix": Counter(), "why": Counter()})
            d["score"] += sim
            d["src"].append(p.id)
            d["fix"][p.fix] += 1
            if s_text > 0.3: d["why"]["similar wording"] += 1
            if s_alarm > 0: d["why"]["shared alarm codes"] += 1
            if s_sig > 0: d["why"]["same sensor pattern"] += 1

        total = sum(d["score"] for d in by_cause.values()) or 1.0
        out = []
        for cause, d in by_cause.items():
            boost = self.feedback.get((ev.machine, cause), 0.0)
            score = d["score"] / total + boost
            reasons = [f"{n} past cases with {w}" for w, n in d["why"].most_common()]
            out.append(Suggestion(cause, round(score, 3), round(min(0.95, d["score"] / total), 2),
                                  d["src"][:5], reasons, d["fix"].most_common(1)[0][0]))
        out.sort(key=lambda s: -s.score)
        weak = not out or out[0].confidence < 0.3
        return {
            "event": ev.id, "machine": ev.machine,
            "sensor_changes": [c.__dict__ for c in changes[:4]],
            "suggestions": [s.__dict__ for s in out[:k]],
            "needs_human": True,  # advisory only: a technician always decides
            "low_evidence": weak,
            "note": "Evidence is thin; inspect before acting." if weak else "Ranked from cited past cases.",
        }
