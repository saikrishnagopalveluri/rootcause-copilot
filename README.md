# Downtime Root-Cause Copilot (NXT27-IAI-03)

Prototype for **NewYear X Thon 2K27**, problem statement **NXT27-IAI-03: Downtime Root-Cause Copilot Using Maintenance Logs and Sensor History**. By Team DOT, ICFAI Business School, Hyderabad.

When a line stops, the copilot does four things:
- reads the operator's note and the alarm codes
- looks at the sensor window around the stop
- finds similar past work orders
- ranks probable causes

Every suggested cause cites the work orders it came from. It also shows which sensor channels changed (step, drift or spike). The copilot is advisory only: a technician confirms the cause. When the evidence is thin, it says so rather than guessing.

> **All data here is simulated.** `rootcause/data.py` generates 500 historical work orders and the held-out test events from templates. These cover 8 failure modes across 6 machines. The numbers below measure the method on synthetic data. They are not a claim about a real plant.

## How it works

1. **Text retrieval.** BM25 over work-order text, with a small dictionary of shop-floor shorthand (brg → bearing, vib → vibration, hyd → hydraulic, and so on).
2. **Alarm matching.** Jaccard overlap of alarm codes.
3. **Sensor change detection.** Simple statistical tests on each channel compare the event window with its baseline. They label each change as a step, a drift or repeated spikes. The resulting "signature" is matched against past cases.
4. **Cited ranking.** The 25 most similar past cases vote for their recorded root cause. Each suggestion carries:
   - the source work-order ids
   - the reasons it was chosen
   - the usual fix
5. **Feedback.** Accepting or rejecting a suggestion adjusts future ranking for that machine.

No language model is used, so nothing can be invented. A local LLM that writes the explanation only from the retrieved evidence is planned for the final round.

## Results (held-out synthetic events, `python -m rootcause.evaluate`)

The test events use **different wording** from the work orders (a separate phrase bank). The shorthand dictionary contains only abbreviations from the work orders.

| Test set (80 events each) | Text only: top-1 / top-3 | Text + alarms: top-1 / top-3 | Text + alarms + sensors: top-1 / top-3 |
| --- | --- | --- | --- |
| Standard | 59% / 69% | 81% / 96% | 100% / 100% |
| Stress (weak signals, 40% of alarms) | 70% / 76% | – | 100% / 100% |
| Gaps (half the events have no sensor change) | 61% / 72% | – | 88% / 100% |

Other results:
- **Problem-statement target** (true cause in the top 3 for at least 60% of cases): met on all sets.
- **Citations:** every suggestion cites at least one work order.
- **Abstaining:** in text-only mode, 15 or 16 events had no matching evidence, and the copilot said so instead of guessing.
- **Speed:** about 2 to 9 ms per event on a laptop.

**Read with care:**
- The synthetic sensor signatures are clean and distinct for each failure mode, which is why sensors push accuracy close to 100%. Real plants have overlapping symptoms, missing tags and sensor faults.
- The feedback loop works (unit-tested), but gave no measurable gain here because accuracy was already at the ceiling.
- Real accuracy has to be measured on anonymised plant history.

## Run

```bash
pip install pytest playwright   # only for tests and screenshots
python -m rootcause.evaluate    # generates data/, writes results.json
python -m rootcause.report      # writes demo/evidence_view.html
pytest -q                       # 5 tests
```

## Next (final round)

- Ingest a CMMS export.
- A TimescaleDB sensor store.
- A FastAPI + React evidence view.
- MQTT for live alarms.
- An optional local LLM that only rephrases cited evidence.
- An evaluation harness on real, anonymised data.

MIT licence.
