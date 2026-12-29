"""Recompute paired gates without fitting, dropping failed runs or bridging gaps."""

import json
import sys
import numpy as np
from fixed_cases import HERE, OLD, rows, keycase, schedule
from support_audit import counts, adjacent
from scan_join import plan


def key(v):
    return (
        v["shape"],
        float(v["mu"]),
        float(v["w"]),
        *(int(v[k]) for k in ("n", "pause", "sign", "m")),
    )


def gather(path, mode, branch):
    data = [r for r in rows(path) if r["branch"] == branch]
    assert sorted(map(key, data)) == plan(mode), (mode, path)
    return data


def clean(v):
    return v["stopped"] == "1" and int(v["clips"]) == int(v["wheel_limit"]) == 0


def score(data):
    good = [r for r in data if clean(r)]
    valid = [r for r in data if r["stopped"] == "1"]
    s = counts(data)
    s.update(
        clean=len(good),
        pre=sum(int(v.get("pre", 0)) for v in data) if "pre" in data[0] else None,
        touch_cases=sum(int(v["wheel_limit"]) > 0 for v in data),
        pairs=adjacent(valid, "second_deg") if len(valid) > 1 else None,
        worst_error_deg=max(
            (abs(float(r["error"])) for r in valid if "error" in r), default=None
        ),
        max_xy=max(float(r["peak_xy_m"]) for r in valid),
    )
    return s


def paired(old, new):
    keep = {key(r) for r in old if clean(r)} & {key(r) for r in new if clean(r)}
    return {
        name: adjacent([r for r in data if key(r) in keep], "second_deg")
        for name, data in [("old", old), ("new", new)]
    }


def fixed():
    results = {}
    for shape, reject in [("step", 212), ("smooth", 204)]:
        before, after, _ = schedule(*keycase(shape))
        with (
            np.load(HERE / f"first/carrier_{shape}.npz") as a,
            np.load(HERE / f"forecast/forecast_{shape}.npz") as b,
        ):
            assert len(a["cmd"]) == reject and a["last_down"][2] > -0.65
            assert len(b["cmd"]) == len(after) and not b["clips"].any()
            np.testing.assert_array_equal(before, b["before"])
            np.testing.assert_array_equal(after, b["cmd"][:, 2])
            for k in ["before", "after"]:
                np.testing.assert_array_equal(a[k], b[k])
            for k in ["cmd", "accepted"]:
                np.testing.assert_array_equal(a[k], b[k][:reject])
            for k in ["pos", "vel", "dq", "down", "gyro", "load", "mit"]:
                np.testing.assert_array_equal(a[k][0], b[k][0])
            for name in ["paced", "settled"]:
                with np.load(HERE / name / f"{name}_{shape}.npz") as c:
                    for k in b.files:
                        np.testing.assert_array_equal(c[k], b[k])
            first = int(
                np.flatnonzero(np.any(a["mit"] != b["mit"][:reject], axis=(1, 2)))[0]
            )
            assert first == (1 if shape == "step" else 24)
            v, w = [
                float(np.max(np.linalg.norm(axis, axis=1)))
                for axis in np.split(
                    np.vstack((b["vel"][-25:], b["last_vel"][:6])), 2, axis=1
                )
            ]
            assert v < 0.03 and w < 0.06
            results[shape] = dict(
                first_change_ms=20 * first,
                end_500ms_mps=v,
                end_500ms_radps=w,
                accepted_match_ticks=reject,
            )
    return results


def main():
    report = dict(training=False, hardware=False, decision="defer", fixed=fixed())
    edge_old = gather(OLD / "carrier_scan/edges.csv", "edges", "carrier")
    rechecked = gather(HERE / "initial_edges.csv", "edges", "carrier")
    for x, y in zip(sorted(edge_old, key=key), sorted(rechecked, key=key)):
        for k in ["stopped", "wheel_limit", "clips"]:
            assert x[k] == y[k], (key(x), k, x[k], y[k])
        for k in ["second_deg", "tilt_deg", "peak_xy_m"]:
            assert bool(x[k]) == bool(y[k])
            if x[k]:
                np.testing.assert_allclose(float(x[k]), float(y[k]), rtol=0, atol=1e-10)
    for name in ("carrier", "split", "paced", "settled", "forecast"):
        d = OLD / "carrier_scan" if name == "carrier" else HERE / name
        g = report[name] = {}
        for mode in ("edges", "boundary", "full", "neighbors", "high"):
            if name == "carrier" and mode in ("neighbors", "high"):
                continue
            records = gather(d / f"{mode}.csv", mode, name)
            if name != "carrier":
                assert all(float(v["ref_change_deg"]) == 0 for v in records)
            if name == "forecast":
                assert all(clean(v) for v in records), mode
            if mode == "edges":
                for mu in ("0.7", "0.9"):
                    selected = [v for v in records if v["mu"] == mu]
                    g["edges" + mu] = score(selected)
                    if name == "forecast":
                        g["paired" + mu] = paired(
                            [v for v in edge_old if v["mu"] == mu], selected
                        )
            else:
                g[mode] = score(records)
                if mode in ("boundary", "full"):
                    for shape in sorted(set(v["shape"] for v in records)):
                        g[mode + "_" + shape] = adjacent(
                            [v for v in records if v["shape"] == shape], "second_deg"
                        )
    report["short"] = {}
    for name in ("carrier", "settled", "bridge", "carry", "forecast"):
        for mode in ("short", "smooth_short"):
            if name == "forecast":
                path = HERE / name / (mode + ".csv")
            elif mode == "smooth_short":
                path = HERE / "short_smooth.csv"
            else:
                path = HERE / (
                    "short.csv" if name in ("carrier", "settled") else "short_join.csv"
                )
            d = gather(path, mode, name)
            r = score(d)
            r["failures"] = [
                (v["w"], v["sign"], int(v["pause"]), v["outcome"], v["refusal_ms"])
                for v in d
                if v["stopped"] != "1"
            ]
            report["short"][name + "_" + mode] = r
    replay = HERE / "forecast/chains"
    for name, n in [("chains", 15), ("stress", 36)]:
        d = rows(replay / f"{name}.csv")
        assert len(d) == n and all(
            v["outcome"] == "complete"
            and v["clips"] == v["touch"] == "0"
            and v["stop_ok"] != "0"
            for v in d
        )
        if name == "stress":
            assert all(v["equal_fields"] == "13" for v in d)
        report[name] = dict(**counts(d), pre=sum(int(v["pre"]) for v in d))
    return report


if __name__ == "__main__":
    summary = main()
    path = HERE / "evidence/audit.json"
    encoded = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--check"]:
        assert encoded == path.read_text()
        print("Paired verification passed. Development-only, G05 deferred.")
    elif sys.argv[1:] == ["--save"]:
        with path.open("x") as out:
            out.write(encoded)
    else:
        raise SystemExit("choose --save or --check")
