from pathlib import Path

from rootcause.data import generate, load
from rootcause.engine import Copilot, detect_changes, tokens

DATA = Path(__file__).resolve().parents[1] / "data"


def setup_module(_):
    generate(DATA)


def test_shorthand_is_normalised():
    assert "bearing" in tokens("DE brg noisy") and "vibration" in tokens("vib high")


def test_change_detection_finds_signature():
    ev = load(DATA / "work_orders.json")[0]
    assert detect_changes(ev.sensors), "a failure window should show at least one sensor change"


def test_every_suggestion_is_cited_and_advisory():
    hist, test = load(DATA / "work_orders.json"), load(DATA / "test_events.json")
    cp = Copilot(hist)
    for ev in test[:20]:
        r = cp.diagnose(ev)
        assert r["needs_human"] is True
        assert all(s["sources"] for s in r["suggestions"])


def test_meets_problem_statement_target():
    hist, test = load(DATA / "work_orders.json"), load(DATA / "test_events.json")
    cp = Copilot(hist)
    hits = sum(ev.cause in [s["cause"] for s in cp.diagnose(ev)["suggestions"]] for ev in test)
    assert hits / len(test) >= 0.6  # PS target: true cause in top 3 for >= 60 %


def test_feedback_changes_ranking():
    hist, test = load(DATA / "work_orders.json"), load(DATA / "test_events.json")
    cp = Copilot(hist)
    ev = next(e for e in test if len(cp.diagnose(e)["suggestions"]) > 1)
    second = cp.diagnose(ev)["suggestions"][1]["cause"]
    for _ in range(10):
        cp.record_feedback(ev.machine, second, True)
    assert cp.diagnose(ev)["suggestions"][0]["cause"] == second
