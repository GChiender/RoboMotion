"""Compare the live window and the reference fits on identical stored simulated XY."""

import csv
import math
import json
import tempfile
import time
from pathlib import Path
from p30w_console.radius import Turns, fit
from p30w_console.sim import Simulator, D, library
from p30w_console.export import csv_rows

root = Path(__file__).resolve().parent
p = root / "physics/extended"
with (p / "fitted.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 18
delta = []
for row in rows:
    with (p / (row["name"] + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    track = Turns()
    subset = []
    for r in data:
        cmd = [
            float(r[k])
            for k in ("cmd_vx", "cmd_vy", "cmd_wz", "req_vx", "req_vy", "req_wz")
        ]
        state = [float(r[k]) for k in ("x", "y", "yaw")]
        track.observe([int(r["cmd_ms"]), -1, *cmd], state)
        if r["phase"] == "turn" and int(r["state_ms"]) >= 2000:
            subset.append(state)
    same = fit(subset, math.copysign(1, float(row["w"])))
    assert abs(same["radius"] - float(row["fitted_m"])) < 1e-6
    m = track.history[-1]
    assert m["radius"] is not None
    delta.append(abs(m["radius"] - same["radius"]))
    print(
        row["name"],
        *(round(a, 6) for a in (m["nominal"], same["radius"], m["radius"], delta[-1])),
    )
print("PASS", len(rows), "different-window max (m)", max(delta))
site = "P44"
rig = D.Environment(site, library()[site][1][4][1], [], "stable")
for req in [(0.17, 0, -0.41)] * 245 + [(0.25, 0, -0.7)] * 180 + [(0.0, 0.0, 0.0)] * 50:
    rig.step(req)
with tempfile.TemporaryDirectory() as tmp:
    fn = Path(tmp) / "turn.csv"
    original = list(
        csv_rows(
            site, "clear", "manual", rig.states[160:], rig.actions[160:], rig.mits[160:]
        )
    )
    with fn.open("w", newline="") as f:
        csv.writer(f).writerows(original)
    sim = Simulator(fn)
    try:
        for _ in range(200):
            if sim.state()["status"] != "loading":
                break
            time.sleep(0.05)
        s = sim.state()
        assert s["status"] == "paused" and len(s["frame"]["turns"]) == 2
        assert list(sim.export(s["generation"])) == original
        print(
            "PASS 475 steps exported, replayed, paused and compared",
            json.dumps(s["frame"]["turns"]),
        )
    finally:
        sim.close()
