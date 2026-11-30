"""Generate the synthetic data, run the held-out evaluation and an ablation."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import random

from .data import MODES, TEST_PHRASES, generate, load, make_event
from .engine import Copilot

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def score(cp: Copilot, test) -> dict:
    top1 = top3 = cited = low = 0
    t0 = time.perf_counter()
    for ev in test:
        r = cp.diagnose(ev)
        causes = [s["cause"] for s in r["suggestions"]]
        top1 += bool(causes) and causes[0] == ev.cause
        top3 += ev.cause in causes
        cited += all(s["sources"] for s in r["suggestions"]) and bool(causes)
        low += r["low_evidence"]
    ms = (time.perf_counter() - t0) * 1000 / len(test)
    n = len(test)
    return {"n": n, "top1": round(top1 / n, 3), "top3": round(top3 / n, 3),
            "cited": round(cited / n, 3), "low_evidence": low, "ms_per_event": round(ms, 1)}


def main() -> None:
    generate(DATA)
    hist, test = load(DATA / "work_orders.json"), load(DATA / "test_events.json")
    results = {
        "text_only": score(Copilot(hist, True, False, False), test),
        "text_alarms": score(Copilot(hist, True, True, False), test),
        "full": score(Copilot(hist, True, True, True), test),
    }
    # stress set: weaker sensor signals (30-60 %), only 40 % of alarms kept, more nuisance alarms
    rng = random.Random(99)
    modes = list(MODES)
    stress = [make_event(rng, i, modes[i % len(modes)], TEST_PHRASES, "ST", 0.4, rng.uniform(0.3, 0.6))
              for i in range(80)]
    results["stress_text_only"] = score(Copilot(hist, True, False, False), stress)
    results["stress_full"] = score(Copilot(hist), stress)
    # feedback loop on the stress set: feedback from the first half, measured on the second half
    cp = Copilot(hist)
    half = len(stress) // 2
    for ev in stress[:half]:
        for s_ in cp.diagnose(ev)["suggestions"]:
            cp.record_feedback(ev.machine, s_["cause"], s_["cause"] == ev.cause)
    results["stress_2nd_half_no_feedback"] = score(Copilot(hist), stress[half:])
    results["stress_2nd_half_with_feedback"] = score(cp, stress[half:])
    # gaps set: half the events come from machines with no usable sensor change (strength 0)
    rng = random.Random(123)
    gaps = [make_event(rng, i, modes[i % len(modes)], TEST_PHRASES, "GP", 0.4, 0.0 if i % 2 else rng.uniform(0.3, 0.6))
            for i in range(80)]
    results["gaps_text_only"] = score(Copilot(hist, True, False, False), gaps)
    results["gaps_full"] = score(Copilot(hist), gaps)
    results["corpus_size"] = len(hist)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    json.dump(results, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
