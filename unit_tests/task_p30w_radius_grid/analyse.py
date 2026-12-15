"""Calculate accepted radii from recorded truth, excluding low-excitation trials."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task_p30w_sim_console/radius/physics"))
from fit import judge  # noqa: E402


def analyse(folder, r):
    p = folder / "raw" / (r["name"] + ".csv")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha"]
    a = np.loadtxt(
        p,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 20, 21),
    )
    assert a[-1, 1] == r["end_ms"] == r["stop_cmd_ms"] + 5000 and (a[:, 12] == 0).all()
    assert (
        np.array_equal(a[:, 0], np.arange(len(a)) * 20)
        and (a[:, 1] - a[:, 0] == 20).all()
    )
    pos = a[:, 0] < r["stop_cmd_ms"]
    assert (a[pos, 2:5] == [r["v"], 0, r["w"]]).all() and (a[~pos, 2:5] == 0).all()
    x = a[pos & (a[:, 1] >= 2000)]
    assert (x[:, 5:8] == [r["v"], 0, r["w"]]).all()
    time = (x[-1, 1] - x[0, 1]) / 1000
    yaw = np.unwrap(x[:, 10])
    dyaw = yaw[-1] - yaw[0]
    assert abs(math.degrees(dyaw) - r["turn_deg"]) < 1e-7
    r.pop("warm_start")
    r.update(
        n=len(x),
        window_s=time,
        speed_m_s=np.linalg.norm(np.diff(x[:, 8:10], axis=0), axis=1).sum() / time,
        yaw_rate_rad_s=dyaw / time,
        body_deg=math.degrees(dyaw),
    )
    if math.copysign(1, r["w"]) * r["body_deg"] < 50:
        r.update(flags="angle")
    else:
        try:
            r.update(
                judge(
                    folder / "raw",
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in ("window_s", "speed_m_s", "yaw_rate_rad_s", "body_deg")
                    },
                )
            )
        except ValueError as e:
            if str(e) != "fit not converged":
                raise
            r.update(flags="convergence")
    r["valid"] = r["flags"] == "ok"
    if r["valid"]:
        r["error_m"] = r["fitted_m"] - r["nominal_m"]
        r["abs_pct"] = abs(r["relative_error_pct"])
    return r


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        t = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        t.writeheader()
        t.writerows(rows)


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "run"
    trials = json.loads((run / "trials.json").read_text())
    assert len(trials) == 140 and {(r["v"], r["w"]) for r in trials} == {
        (i / 10, s * j / 10) for i in range(1, 11) for j in range(1, 8) for s in [1, -1]
    }
    rows = [analyse(run, r) for r in trials]
    write(run / "fitted.csv", rows)
    (run / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False)
    )
    print(
        "Steps",
        sum(r["end_ms"] // 20 for r in rows),
        "Flags",
        Counter(r["flags"] for r in rows),
        "Stopped",
        sum(r["stopped"] for r in rows),
    )
    for r in rows:
        if not r["valid"] and abs(r["w"]) != 0.1:
            print(
                r["name"],
                r["flags"],
                r.get("fitted_m"),
                r.get("rmse_mm"),
                r.get("radius_change"),
            )
    for i in range(1, 8):
        for s in (1, -1):
            g = [r for r in rows if r["w"] == s * i / 10 and r["valid"]]
            if g:
                print(
                    s * i / 10,
                    len(g),
                    "MAPE %.2f, radius" % np.mean([r["abs_pct"] for r in g]),
                    " ".join("%.3f" % r["fitted_m"] for r in g),
                )
