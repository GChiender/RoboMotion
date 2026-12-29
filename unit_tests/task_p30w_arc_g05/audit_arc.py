"""Read-only completeness, raw replay and paired evidence checks."""

import json
from pathlib import Path
import sys
import numpy as np
from fixed_cases import rows
from run_arc import matrix, MODES
from waypoints import waypoints
from arc import envelope, AimPlan

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "verified"
OLD = ROOT.parent / "task_p30w_reversal_g05" / "verified"


def equal(a, b):
    np.testing.assert_allclose(a, float(b), rtol=0, atol=1.0e-8)


def key(r):
    return (r["mode"], float(r["mu"]), float(r["r"]), int(r["n"]), int(r["m"]))


def collect(name):
    a = rows(DATA / name / "scores.csv")
    assert list(map(key, a)) == list(
        waypoints() if name == "waypoints" else matrix(name)
    )
    for s in a:
        mode, mu, r, n, m = key(s)
        assert s["status"] == (
            "deadline" if mode in ("joined", "timed") else "released"
        )
        equal(-r * m * 0.02 * 180 / np.pi, s["target_deg"])
        equal(float(s["end_deg"]) - float(s["target_deg"]), s["error"])
        if mode in ("both", "timed", "angle"):
            assert float(s["cycle_wz"]) <= 1.3 and float(s["cycle_psi_dot"]) <= 1.3
            assert int(s["clips"]) == int(s["wheel"]) == 0 and int(s["quiet500"]) == 1
    return a


def raw(cases):
    assert len(list((DATA / "cases").glob("*.npz"))) == len(cases) == 90
    for row in cases:
        mode, mu, r, n, m = key(row)
        with np.load(DATA / "cases" / row["record"]) as d:
            start, off = int(d["start"]), int(d["off"])
            cmd = d["request"]
            assert start >= n + 1 and len(cmd) == off + 75
            assert (
                np.all(cmd[: start - 1] == r)
                and cmd[start - 1] == 0
                and np.all(cmd[off:] == 0)
            )
            assert len(d["body"]) == len(d["normal"]) == 40 * len(cmd)
            if mode in ("joined", "timed"):
                assert off == start + m and np.all(cmd[start:off] == -r)
            else:
                plan = AimPlan(-r * 0.02 * m)
                for i in range(start, off + 1):
                    equal(plan.next(d["gyro"][i], d["down"][i]), cmd[i])
                assert plan.status == "released"
            if mode in ("joined", "shared"):
                with np.load(
                    DATA / "cases" / ("joined_" + row["record"].split("_", 1)[1])
                ) as base:
                    for k in ["body", "normal", "mit", "accepted", "gyro", "down"]:
                        count = start * (40 if k in ("normal", "body") else 1)
                        np.testing.assert_array_equal(d[k][:count], base[k][:count])
            v = 0.0
            for i, x in enumerate(cmd):
                cap = (
                    1.3 if mode == "joined" or (mode == "shared" and i < start) else 0.8
                )
                v += max(-0.1, min(0.1, max(-cap, min(cap, x)) - v))
                assert abs(d["accepted"][i] - v) < 1e-10
            y = np.degrees(np.unwrap(d["yaw"]))
            equal(np.median(y[-25:]) - y[start], row["end_deg"])
            equal(y[off] - y[start], row["release_deg"])
            equal(y[start + m] - y[start], row["deadline_deg"])
            equal(d["clips"].sum(), row["clips"])
            body = d["body"]
            equal(abs(body[:, 5]).max(), row["cycle_wz"])
            equal(abs(body[start * 40 :, 5]).max(), row["wz"])
            f = d["normal"][:, 2]
            equal(f.max(), row["cycle_rl_n"])
            equal(
                np.max(np.convolve(f, np.ones(40), "valid")) / 40, row["cycle_rl_20n"]
            )
            equal(f.sum() * 0.0005, row["cycle_rl_ns"])
            equal(f[start * 40 :].max(), row["rl_n"])
            quiet = body[-1000:, :6]
            assert np.linalg.norm(quiet[:, :3], axis=1).max() < 0.03
            assert np.linalg.norm(quiet[:, 3:], axis=1).max() < 0.06


def stats(a):
    def series(k):
        return np.array([float(s[k]) for s in a])

    res = dict(
        n=len(a),
        quiet=int(series("quiet500").sum()),
        within2=int(sum(abs(series("error")) <= 2)),
        mae=float(abs(series("error")).mean()),
        first_error=float(max(abs(series("first_deg") - series("first_request_deg")))),
        over=int(sum(series("cycle_over_ms") > 0)),
        pre=int(series("pre").sum()),
        pre_trials=int(sum(series("pre") > 0)),
        wheel=int(series("wheel").sum()),
        clips=int(series("clips").sum()),
    )
    for k in (
        "active_s",
        "settle_s",
        "cycle_wz",
        "cycle_psi_dot",
        "cycle_rl_n",
        "cycle_rl_20n",
        "cycle_rl_ns",
        "cycle_rl_mean",
        "cycle_all_n",
        "error",
        "max_xy",
        "rl_n",
        "rl_20n",
        "wz",
        "over_ms",
    ):
        x = abs(series(k))
        res[k] = [float(x.min()), float(x.mean()), float(x.max())]
    return res


def contact():
    pairs = rows(ROOT / "contact/paired/paired.csv")
    assert len(pairs) == 17
    for r in pairs:
        with np.load(ROOT / "contact/paired" / r["record"]) as d:
            equal(d["normal"][:, 2].max(), r["candidate_rl_n"])
            equal(d["normal"][:960, 2].max(), r["joined_early_rl_n"])
            assert int(r["candidate_quiet500"]) == 1 and int(r["candidate_clips"]) == 0
    a, b = [rows(ROOT / "contact" / p) for p in ("before.csv", "sweep.csv")]
    assert len(a) == len(b) == 270
    assert all(
        (i["shape"], i["mu"], i["pause"]) == (j["shape"], j["mu"], j["pause"])
        for i, j in zip(a, b)
    )
    return dict(
        reduced=sum(float(i["full"]) > float(j["full"]) for i, j in zip(a, b)),
        worst=max(float(s["full"]) for s in b),
    )


def run():
    a = collect("cases")
    raw(a)
    result = {mode: stats([d for d in a if d["mode"] == mode]) for mode in MODES}
    old = {
        (float(i["mu"]), float(i["rate"]), int(i["pre_ticks"]), int(i["duration"])): i
        for i in rows(OLD / "phase.csv")
        if i["branch"] == "integrated"
    }
    prev = collect("base")
    assert len(prev) == 288
    for r in prev:
        k = key(r)[1:]
        if k in old:
            equal(float(old[k]["error"]), r["error"])
    for name in ("base", "phase", "waypoints"):
        s = collect(name)
        result[name] = stats(s)
        for m in (50, 150):
            b = [d for d in s if int(d["m"]) == m]
            if not b:
                continue
            u = [d for d in prev if int(d["m"]) == m]
            assert [key(i)[1:] for i in b] == [key(j)[1:] for j in u]
            g = stats(b)
            for metric in ["cycle_rl_n", "cycle_rl_20n", "rl_n", "cycle_all_n"]:
                g[metric + "_lower"] = sum(
                    float(j[metric]) < float(i[metric]) for i, j in zip(u, b)
                )
            result[name + str(m)] = g
    checks = collect("check")
    for mode in ("angle", "both"):
        part = [s for s in checks if s["mode"] == mode]
        result["check_" + mode] = stats(part)
        result["near_" + mode] = stats([s for s in part if int(s["m"]) in (49, 51)])
    result["short"] = stats(collect("short"))
    result["contact"] = contact()
    result["reference"] = [envelope(-1.2, 1.3, 50, 1.3), envelope(-0.7, 1.3, 50)]
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    text = run()
    if "--check" in sys.argv:
        assert text == (ROOT / "evidence/audit.json").read_text()
        print(
            "Verified 90 traces, phase matrices, waypoint, intermediate friction and contact evidence"
        )
    else:
        print(text, end="")
