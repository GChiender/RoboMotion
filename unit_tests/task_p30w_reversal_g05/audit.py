"""Recalculate development comparisons, with raw paired checks and no dropped trials."""

import json
import sys
import numpy as np
from fixed_cases import rows
from baseline.short_history import key
from trials import cases
from focus import focus_cases, OLD, ROOT, WINDOW, loads

DATA = ROOT / "verified"


def equal(a, b):
    np.testing.assert_allclose(a, float(b), atol=1e-8, rtol=0)


def vector(rr, k):
    return np.array([float(r[k]) for r in rr])


def describe(rr, k, absolute=False):
    v = vector(rr, k)
    if absolute:
        v = abs(v)
    return dict(min=float(min(v)), mean=float(np.mean(v)), max=float(max(v)))


def grids():
    out = {}
    for label in ("both", "seam", "edges", "high", "neighbors", "boundary", "full"):
        rr = rows(DATA / (label + ".csv"))
        base = rows(OLD / "brake" / (label + ".csv"))
        assert sorted(map(key, rr)) == sorted(cases(label))
        assert list(map(key, rr)) == list(map(key, base))
        assert all(
            r["outcome"] == "complete"
            and r["stopped"] == "1"
            and int(r["wheel_limit"]) == int(r["clips"]) == 0
            and float(r["ref_change_deg"]) == 0
            for r in rr
        )
        changes = sum(
            {**a, "branch": ""} != {**b, "branch": ""}
            for a, b in zip(rr, base, strict=True)
        )
        out[label] = dict(
            n=len(rr),
            different=changes,
            pre_before=int(sum(vector(base, "pre"))),
            pre_after=int(sum(vector(rr, "pre"))),
            error=describe(rr, "error", True),
        )
        if label == "seam":
            old, new = [
                vector([r for r in group if r["shape"] == "smooth"], "peak_xy_m")
                for group in (base, rr)
            ]
            assert len(old) == 135 and (new <= old).all()
            out["shaped135"] = dict(
                better=int((new < old).sum()),
                same=int((new == old).sum()),
                worst=[max(old), max(new)],
            )
        if label == "both":
            out["reverse24"] = [
                describe(
                    [v for v in group if int(v["pause"]) <= 12 and v["sign"] == "-1"],
                    "error",
                    True,
                )
                for group in [base, rr]
            ]
    for label, count in (("chains", 15), ("stress", 36)):
        rr = rows(DATA / "chains" / (label + ".csv"))
        assert len(rr) == count and all(
            r["outcome"] == "complete"
            and r["stop_ok"] != "0"
            and r["touch"] == r["clips"] == "0"
            for r in rr
        )
        out[label] = dict(n=count, pre=int(sum(vector(rr, "pre"))))
    return out


def focus():
    rr = rows(DATA / "focus/paired.csv")
    assert len(rr) == 50 and len(set(r["record"] for r in rr)) == 50
    for a, b, case in zip(rr[::2], rr[1::2], focus_cases(), strict=True):
        sh, mu, rate, n, g, s, m = case
        assert a["branch"] == "brake_contact" and b["branch"] == "integrated"
        for r in (a, b):
            assert (
                r["shape"],
                float(r["mu"]),
                float(r["rate"]),
                int(r["pause"]),
                int(r["sign"]),
            ) == (sh, mu, rate, g, s)
            assert (
                r["quiet500"] == "1"
                and r["touch"] == r["clips"] == "0"
                and float(r["min_nm"]) > 0
            )
            with np.load(DATA / "focus" / r["record"]) as d:
                if r is a:
                    before = {k: d[k] for k in ("before", "after", "cmd", "accepted")}
                else:
                    for k in before:
                        np.testing.assert_array_equal(before[k], d[k])
                np.testing.assert_array_equal(d["cmd"][:, 2], d["after"])
                assert np.max(np.abs(np.diff(d["accepted"][:, 2]))) <= 0.100000001
                angle = np.degrees(np.median(np.unwrap(d["yaw"])[-25:]) - d["yaw"][0])
                equal(angle, r["end"])
                equal(angle - np.degrees(0.02 * d["after"].sum()), r["error"])
                equal(np.degrees(0.02 * d["accepted"][:, 2].sum()), r["accepted"])
                v = d["phys"]
                assert len(v) == len(d["cmd"]) * 40
                assert (
                    np.linalg.norm(v[-1000:, :3], axis=1).max() < 0.03
                    and np.linalg.norm(v[-1000:, 3:], axis=1).max() < 0.06
                )
                equal(np.max(abs(v[:, 5])), r["phys_peak"])
                xy = np.vstack((d["pos"][:, :2], d["last_pose"][:2]))
                radial = np.linalg.norm(xy - xy[0], axis=1)
                equal(radial.max(), r["peak_xy_m"])
                equal(radial[-1], r["drift_m"])
                equal(np.min(d["margin"]), r["min_nm"])
                for prefix, norm in [
                    ("early_", d["normal"][:WINDOW]),
                    ("", d["normal"]),
                ]:
                    for k, val in loads(norm).items():
                        equal(val, r[prefix + k])
        if a["group"] == "direct":
            assert float(b["early_rl_n"]) < float(a["early_rl_n"])
        if a["group"] == "shaped":
            assert float(b["peak_xy_m"]) < float(a["peak_xy_m"])
        if a["group"] == "reversal":
            assert abs(float(b["error"])) < 2
    out = {}
    for g in ("direct", "shaped", "quiet", "reversal"):
        out[g] = {}
        for name in ("brake_contact", "integrated"):
            subset = [r for r in rr if r["group"] == g and r["branch"] == name]
            out[g][name] = {
                "count": len(subset),
                **{
                    k: describe(subset, k, k == "error")
                    for k in (
                        "error",
                        "peak_xy_m",
                        "drift_m",
                        "early_rl_n",
                        "early_rl_20n",
                        "early_rl_ns",
                        "rl_n",
                        "rl_20n",
                        "all_n",
                        "gyro_peak",
                        "phys_peak",
                        "min_nm",
                    )
                },
            }
    return out


def phases():
    rr = rows(DATA / "phase.csv")
    assert len(rr) == 316
    for a, b in zip(rr[::2], rr[1::2], strict=True):
        assert all(
            a[k] == b[k]
            for k in ("mu", "rate", "pre_ticks", "duration", "requested_deg")
        )
        assert a["branch"] == "brake_contact" and b["branch"] == "integrated"
        assert (
            b["stopped"] == "1"
            and int(b["clips"]) == 0
            and int(b["wheel_limit"]) == 0
            and float(b["ref_change_deg"]) == 0
        )
    out = {}
    for name in ("brake_contact", "integrated"):
        subset = [v for v in rr if v["branch"] == name and int(v["duration"]) == 150]
        assert {
            (float(v["mu"]), float(v["rate"]), int(v["pre_ticks"])) for v in subset
        } == {
            (mu, r, n)
            for mu in (0.5, 0.7, 0.9)
            for r in (-1.3, 1.3)
            for n in range(150, 174)
        }
        stable = [v for v in subset if v["stopped"] == "1"]
        out[name] = dict(
            count=len(subset),
            stable=len(stable),
            clips=sum(int(v["clips"]) > 0 for v in subset),
            wheel=sum(int(v["wheel_limit"]) > 0 for v in subset),
            paired_mae=float(
                np.mean(
                    [
                        abs(float(v["error"]))
                        for v, w in zip(subset, rr[::2][:144])
                        if w["stopped"] == "1"
                    ]
                )
            ),
            error=describe(stable, "error", True),
            within2=int(sum(abs(vector(stable, "error")) <= 2)),
        )
    return out


if __name__ == "__main__":
    report = {
        "simulation_only": True,
        "g05": "defer",
        "grids": grids(),
        "focus": focus(),
        "phase": phases(),
    }
    target = ROOT / "evidence/audit.json"
    body = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    if sys.argv[1:] == ["--save"]:
        with target.open("x") as f:
            f.write(body)
    else:
        assert sys.argv[1:] == ["--check"] and body == target.read_text()
    print("Verified all groups and raw pairs.", report["phase"])
