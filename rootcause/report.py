"""Render an evidence view (HTML) for three simulated stoppages: ranked causes, cited
work orders and the sensor channels that changed."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .data import load
from .engine import Copilot

ROOT = Path(__file__).resolve().parents[1]


def spark(series: list[float], w: int = 300, h: int = 70, mark: int = 70) -> str:
    lo, hi = min(series), max(series)
    rng = (hi - lo) or 1
    pts = " ".join(f"{i * w / (len(series) - 1):.1f},{h - 6 - (v - lo) / rng * (h - 12):.1f}" for i, v in enumerate(series))
    x = mark * w / (len(series) - 1)
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}"><line x1="{x}" y1="0" x2="{x}" y2="{h}" '
            f'stroke="#c0392b" stroke-dasharray="4 3"/><polyline fill="none" stroke="#1f4e79" stroke-width="1.6" points="{pts}"/></svg>')


def main() -> None:
    hist = load(ROOT / "data" / "work_orders.json")
    test = load(ROOT / "data" / "test_events.json")
    by_id = {e.id: e for e in hist}
    cp = Copilot(hist)
    picks = [test[0], test[2], test[4]]  # bearing wear, hydraulic leak, VFD overheating
    cards = []
    for ev in picks:
        r = cp.diagnose(ev)
        sug = "".join(
            f'<li><b>{html.escape(s["cause"])}</b> <span class="c">confidence {s["confidence"]:.2f}</span>'
            f'<div class="why">{html.escape("; ".join(s["evidence"]))}</div>'
            f'<div class="fix">Usual fix: {html.escape(s["fix"])}</div>'
            f'<div class="src">Sources: ' + ", ".join(
                f'<span title="{html.escape(by_id[x].text)}">{x}</span>' for x in s["sources"]) + '</div></li>'
            for s in r["suggestions"])
        quote = by_id[r["suggestions"][0]["sources"][0]]
        charts = "".join(
            f'<div class="ch"><div>{c["channel"]} · {c["kind"]} {c["direction"]}</div>{spark(ev.sensors[c["channel"]])}</div>'
            for c in r["sensor_changes"][:3]) or "<i>No sensor change found</i>"
        cards.append(f'''<section><h2>{ev.id} · {ev.machine}</h2>
<p class="q">Operator note: "{html.escape(ev.text)}"<br>Alarms: {html.escape(", ".join(ev.alarms))}</p>
<div class="grid"><div><h3>Ranked probable causes</h3><ol>{sug}</ol>
<p class="cite">Top source {quote.id} ({quote.date}): "{html.escape(quote.text)}"</p></div>
<div><h3>Sensor changes in the event window</h3>{charts}</div></div>
<p class="adv">Advisory only: a technician confirms the cause before any work. Accept / reject feeds the ranking.</p></section>''')
    res = json.loads((ROOT / "results.json").read_text())
    page = f'''<!doctype html><meta charset="utf-8"><title>Downtime Root-Cause Copilot</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;background:#f4f6f9;color:#1b2430}}
h1{{margin:0 0 4px}}section{{background:#fff;border-radius:10px;padding:16px 20px;margin:16px 0;box-shadow:0 1px 3px #0002}}
.grid{{display:grid;grid-template-columns:1.2fr 1fr;gap:20px}}.q{{color:#444}}.c{{color:#1f4e79;font-size:12px}}
.why,.fix,.src{{font-size:13px;color:#555}}.src span{{background:#eef3f8;border-radius:4px;padding:1px 5px;margin-right:3px}}
.cite{{font-size:13px;border-left:3px solid #1f4e79;padding-left:8px}}.ch{{font-size:13px;margin-bottom:6px}}
.adv{{font-size:12px;color:#8a5a00}}.tag{{font-size:12px;color:#666}}</style>
<h1>Downtime Root-Cause Copilot</h1><div class="tag">Prototype on SIMULATED plant data · {res["corpus_size"]} synthetic work orders ·
held-out top-3 accuracy {res["full"]["top3"]:.0%} · every suggestion cited</div>{"".join(cards)}'''
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo" / "evidence_view.html").write_text(page, encoding="utf-8")
    print("wrote demo/evidence_view.html")


if __name__ == "__main__":
    main()
