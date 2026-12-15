"""Validate raw controls, circle stationarity and omission labels independently."""

import csv, math, hashlib, json, itertools
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
assert __debug__


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def verify(folder):
    plan = json.loads((folder / "plan.json").read_text())
    assert plan["site"] == "P44"
    assert plan["script_sha"] == sha(
        root / ("measure.py" if folder.name == "baseline" else "measure_extended.py")
    )
    data = table(folder / "fitted.csv")
    assert len(data) == 18 and {(float(r["v"]), float(r["w"])) for r in data} == set(
        itertools.product([0.15, 0.25, 0.35], [0.3, 0.5, 0.7, -0.3, -0.5, -0.7])
    )
    count = 0
    for r in data:
        p = folder / (r["name"] + ".csv")
        assert sha(p) == r["sha"]
        v, w = float(r["v"]), float(r["w"])
        stop = int(r["stop_cmd_ms"])
        rows = table(p)
        count += len(rows)
        for i, s in enumerate(rows):
            assert int(s["state_ms"]) == 20 * (i + 1) and int(s["cmd_ms"]) == 20 * i
            assert s["contact"] == "0"
            assert (float(s["req_vx"]), float(s["req_vy"]), float(s["req_wz"])) == (
                (v, 0, w) if i * 20 < stop else (0, 0, 0)
            )
            assert float(s["cmd_vy"]) == 0
        assert rows[-1]["still"] == ("1" if r["stopped"] == "True" else "0")
        assert not r["collision_ms"]
        seg = rows[99 : stop // 20]
        z = np.array([[float(s["x"]), float(s["y"])] for s in seg])
        d = z - [float(r["center_x"]), float(r["center_y"])]
        distance = np.linalg.norm(d, axis=1)
        error = distance - float(r["fitted_m"])
        assert abs(error.mean()) < 1e-9
        assert np.max(abs((d.T @ (error / distance)) / len(error))) < 1e-9
        assert abs(math.sqrt(np.mean(error**2)) * 1000 - float(r["rmse_mm"])) < 1e-8
        if folder.name == "extended":
            assert r["flags"] == "ok"
            assert p.read_bytes() == (root / "repeated" / p.name).read_bytes()
            assert rows[: stop // 20] == table(root / "repeated" / p.name)[: stop // 20]
            first = table(root / "baseline" / p.name)
            head = first[: sum(x["phase"] == "turn" for x in first)]
            assert rows[: len(head)] == head
    print(
        folder.name,
        len(data),
        count,
        "accepted",
        sum(x["flags"] == "ok" for x in data),
        "clearance min",
        min(float(x["actual_min_center_gap_m"]) for x in data),
    )
    return data


a, b = verify(root / "baseline"), verify(root / "extended")
assert (root / "extended/fitted.csv").read_bytes() == (
    root / "repeated/fitted.csv"
).read_bytes()
for key in ("short", "not_stopped", "radius_drift", "angle", "residual"):
    print(key, [x["name"] for x in a if key in x["flags"]])
for d in (1, -1):
    fit = {
        (float(x["v"]), abs(float(x["w"]))): float(x["fitted_m"])
        for x in b
        if d * float(x["w"]) > 0
    }
    for v in (0.15, 0.25, 0.35):
        assert fit[v, 0.3] > fit[v, 0.5] > fit[v, 0.7]
    for w in (0.3, 0.5, 0.7):
        assert fit[0.15, w] < fit[0.25, w] < fit[0.35, w]
print("repeat, controls, prefix, fit residuals and monotonic trends verified")
