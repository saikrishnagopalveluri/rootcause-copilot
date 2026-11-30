"""Synthetic plant history for the prototype.

Everything here is SIMULATED. It is generated from templates so the copilot can be
built and measured before real plant data is available. Two separate phrase banks are
used: one for the historical corpus and one for the held-out test events, so the test
is not just matching sentences the corpus already contains.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

MACHINES = ["PRESS-01", "PRESS-02", "CONV-03", "PUMP-04", "CNC-05", "PACK-06"]

# Each failure mode: root cause, typical alarms, sensor signature, fix.
# signature: channel -> (kind, magnitude). kind is step / drift / spike.
MODES = {
    "bearing_wear": {
        "cause": "Bearing wear on drive motor",
        "alarms": ["A210 HIGH VIBRATION", "A215 MOTOR TEMP HIGH"],
        "sig": {"vibration": ("drift", 2.5), "motor_temp": ("drift", 9.0)},
        "fix": "Replaced drive-end bearing, greased, checked alignment",
    },
    "belt_slip": {
        "cause": "Conveyor belt slip / low tension",
        "alarms": ["A320 SPEED DEVIATION", "A322 JAM SENSOR"],
        "sig": {"speed": ("step", -18.0), "motor_current": ("step", -2.0)},
        "fix": "Re-tensioned belt, cleaned drive pulley lagging",
    },
    "hydraulic_leak": {
        "cause": "Hydraulic leak / low oil level",
        "alarms": ["A110 LOW HYD PRESSURE", "A112 OIL LEVEL LOW"],
        "sig": {"pressure": ("drift", -22.0), "oil_temp": ("drift", 6.0)},
        "fix": "Replaced cracked hose fitting, topped up oil",
    },
    "sensor_fault": {
        "cause": "Faulty proximity / position sensor",
        "alarms": ["A501 SENSOR SIGNAL LOST", "A505 POSITION TIMEOUT"],
        "sig": {"position_signal": ("spike", 40.0)},
        "fix": "Replaced proximity sensor and cable, re-taught position",
    },
    "overheating_vfd": {
        "cause": "VFD overheating (blocked cooling)",
        "alarms": ["A640 DRIVE OVERTEMP", "A642 DC BUS OVERVOLT"],
        "sig": {"drive_temp": ("step", 14.0), "motor_current": ("spike", 6.0)},
        "fix": "Cleaned VFD heatsink and cabinet filter, replaced cooling fan",
    },
    "coolant_clog": {
        "cause": "Coolant line clogged",
        "alarms": ["A720 COOLANT FLOW LOW", "A215 MOTOR TEMP HIGH"],
        "sig": {"coolant_flow": ("step", -12.0), "motor_temp": ("drift", 5.0)},
        "fix": "Flushed coolant line, replaced filter",
    },
    "air_pressure_drop": {
        "cause": "Compressed-air supply drop",
        "alarms": ["A801 LOW AIR PRESSURE", "A505 POSITION TIMEOUT"],
        "sig": {"air_pressure": ("step", -1.6)},
        "fix": "Fixed leaking push-fit on air header, drained receiver",
    },
    "tool_wear": {
        "cause": "Worn cutting tool / die",
        "alarms": ["A903 SPINDLE LOAD HIGH", "A905 QUALITY REJECT RATE"],
        "sig": {"spindle_load": ("drift", 18.0), "vibration": ("drift", 1.0)},
        "fix": "Changed tool insert, updated tool-life counter",
    },
}

CHANNELS = ["vibration", "motor_temp", "speed", "motor_current", "pressure", "oil_temp",
            "position_signal", "drive_temp", "coolant_flow", "air_pressure", "spindle_load"]
BASELINE = {"vibration": 3.0, "motor_temp": 55.0, "speed": 100.0, "motor_current": 12.0,
            "pressure": 140.0, "oil_temp": 45.0, "position_signal": 5.0, "drive_temp": 40.0,
            "coolant_flow": 30.0, "air_pressure": 6.2, "spindle_load": 45.0}
NOISE = {"vibration": 0.25, "motor_temp": 0.8, "speed": 1.2, "motor_current": 0.4,
         "pressure": 2.0, "oil_temp": 0.6, "position_signal": 1.0, "drive_temp": 0.6,
         "coolant_flow": 0.8, "air_pressure": 0.08, "spindle_load": 1.5}

# Phrase bank A: historical work orders (shop-floor shorthand on purpose).
CORPUS_PHRASES = {
    "bearing_wear": ["brg noisy on DE side, vib high, mtr hot", "grinding noise from motor brg, vibration trending up",
                     "motor bearing rumble, temp climbing", "DE brg worn, excess vib"],
    "belt_slip": ["belt slipping, line speed dropping", "conv belt loose, product stalling",
                  "blt slip at head pulley, jam sensor tripping", "low belt tension, speed dev alarm"],
    "hydraulic_leak": ["oil on floor under press, hyd press low", "hyd hose weeping, pressure drop",
                       "low hyd pressure, oil lvl low in tank", "leak at fitting, press not building pressure"],
    "sensor_fault": ["prox sensor dropping out, position timeout", "sensor sig lost intermittently",
                     "pos sensor flaky, cable damaged?", "prox not detecting, machine waiting"],
    "overheating_vfd": ["drive overtemp trip, cabinet hot", "VFD tripped on overtemp, fan not spinning",
                        "inverter fault overtemp, filter clogged", "drv trip, DC bus overvolt then overtemp"],
    "coolant_clog": ["coolant not flowing, spindle warm", "low coolant flow alarm, line blocked",
                     "coolant pump running but no flow", "chips blocking coolant line"],
    "air_pressure_drop": ["low air alarm, cylinders slow", "air press dropped, pneumatics sluggish",
                          "hissing at air header, pressure low", "comp air low, position timeout on clamp"],
    "tool_wear": ["spindle load high, rough finish", "tool worn, rejects up",
                  "insert chipped, load alarm", "die worn, burrs on parts"],
}
# Phrase bank B: how operators describe NEW stoppages (different wording).
TEST_PHRASES = {
    "bearing_wear": ["line stopped, loud humming from the motor end and it feels hot", "machine shaking more than usual then tripped"],
    "belt_slip": ["product piling up, conveyor running slow", "items not moving properly on the conveyor, jam light on"],
    "hydraulic_leak": ["press lost force, puddle near the unit", "ram not reaching pressure, smell of oil"],
    "sensor_fault": ["cycle waits forever at the same step", "machine says part not present but it is there"],
    "overheating_vfd": ["drive panel tripped, cabinet very warm", "motor controller fault after running an hour"],
    "coolant_clog": ["no coolant coming out at the tool", "spindle area getting hot, coolant weak"],
    "air_pressure_drop": ["clamps closing slowly, air gauge reading low", "pneumatic actuators weak across the cell"],
    "tool_wear": ["surface finish bad, more scrap than normal", "cutting sounds rough and load meter is high"],
}

SENSOR_LEN = 120  # samples per window (e.g. 1 per 30 s = 1 hour)
CHANGE_AT = 70


@dataclass
class Event:
    id: str
    machine: str
    date: str
    text: str
    alarms: list[str]
    mode: str  # ground truth (hidden from the copilot at test time)
    cause: str
    fix: str
    sensors: dict[str, list[float]] = field(default_factory=dict)


def _sensors(rng: random.Random, mode: str, strength: float) -> dict[str, list[float]]:
    sig = MODES[mode]["sig"]
    out = {}
    for ch in CHANNELS:
        base, sd = BASELINE[ch], NOISE[ch]
        series = [base + rng.gauss(0, sd) for _ in range(SENSOR_LEN)]
        if ch in sig:
            kind, mag = sig[ch]
            mag *= strength
            for t in range(CHANGE_AT, SENSOR_LEN):
                if kind == "step":
                    series[t] += mag
                elif kind == "drift":
                    series[t] += mag * (t - CHANGE_AT) / (SENSOR_LEN - CHANGE_AT)
                elif kind == "spike" and rng.random() < 0.25:
                    series[t] += mag * rng.choice([-1, 1])
        out[ch] = [round(v, 3) for v in series]
    return out


def make_event(rng: random.Random, i: int, mode: str, phrases: dict, prefix: str,
               alarm_keep: float, strength: float) -> Event:
    m = MODES[mode]
    alarms = [a for a in m["alarms"] if rng.random() < alarm_keep] or [rng.choice(m["alarms"])]
    # unrelated nuisance alarm sometimes
    if rng.random() < 0.3:
        other = rng.choice([k for k in MODES if k != mode])
        alarms.append(rng.choice(MODES[other]["alarms"]))
    day = 1 + i % 28
    return Event(
        id=f"{prefix}-{i:04d}", machine=rng.choice(MACHINES),
        date=f"2026-{1 + i % 10:02d}-{day:02d}", text=rng.choice(phrases[mode]),
        alarms=alarms, mode=mode, cause=m["cause"], fix=m["fix"],
        sensors=_sensors(rng, mode, strength),
    )


def generate(out_dir: Path, n_corpus: int = 500, n_test: int = 80, seed: int = 7) -> None:
    rng = random.Random(seed)
    modes = list(MODES)
    corpus = [make_event(rng, i, rng.choice(modes), CORPUS_PHRASES, "WO", 0.8, rng.uniform(0.8, 1.2))
              for i in range(n_corpus)]
    # held-out: new wording, fewer alarms, weaker signals
    test = [make_event(rng, i, modes[i % len(modes)], TEST_PHRASES, "EV", 0.6, rng.uniform(0.5, 1.0))
            for i in range(n_test)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "work_orders.json").write_text(json.dumps([asdict(e) for e in corpus]), encoding="utf-8")
    (out_dir / "test_events.json").write_text(json.dumps([asdict(e) for e in test]), encoding="utf-8")


def load(path: Path) -> list[Event]:
    return [Event(**d) for d in json.loads(path.read_text(encoding="utf-8"))]
