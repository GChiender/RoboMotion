"""Match all rows to the frozen case IDs, including previous refusals."""

from pathlib import Path
import json
import sys
import numpy as np
from fixed_cases import rows
from trials import cases
from baseline.short_history import key, verify
from support_audit import adjacent, counts

ROOT = Path(__file__).resolve().parent
BRAKE = sys.argv[2:] == ["--brake"] and __name__ == "__main__"
OUT = ROOT / ("brake" if BRAKE else "final")
CANDIDATE = "brake_contact" if BRAKE else "transition"


def avg_max(a):
    return [float(np.mean(a)), float(max(a))]


def group(rr):
    return dict(
        **counts(rr),
        pre=sum(int(r["pre"]) for r in rr),
        mae_max=avg_max([abs(float(r["error"])) for r in rr if r["stopped"] == "1"]),
        pairs=adjacent(rr, "second_deg"),
    )


def audit():
    report = {"training": False, "hardware": False, "decision": "defer"}
    old = rows(ROOT / "baseline/history.csv")
    verify(old)
    baseline = {key(r): r for r in old}
    for mode in ("both", "seam", "edges", "high", "neighbors", "boundary", "full"):
        rr = rows(OUT / (mode + ".csv"))
        assert sorted(map(key, rr)) == sorted(cases(mode))
        assert all(
            v["stopped"] == "1"
            and v["outcome"] == "complete"
            and int(v["clips"]) == int(v["wheel_limit"]) == 0
            and float(v["ref_change_deg"]) == 0
            for v in rr
        )
        report[mode] = group(rr)
        if mode == "both":
            paired = {key(v): v for v in rr}
            assert set(paired) == set(baseline)
            for shape in ("step", "smooth"):
                known = [v for v in old if v["shape"] == shape and v["stopped"] == "1"]
                new = [paired[key(v)] for v in known]
                report[shape + "_matched"] = {
                    "n": len(known),
                    "old": group(known),
                    "new": group(new),
                }
                report[shape + "_all"] = group([v for v in rr if v["shape"] == shape])
        if mode in ("full", "boundary"):
            for shape in sorted(set(v["shape"] for v in rr)):
                report[mode + "_" + shape] = group(
                    [v for v in rr if v["shape"] == shape]
                )
    focus = rows(OUT / "focus/paired.csv")
    assert len(focus) == 38
    detail = {}
    for v in focus:
        sh, g, branch = v["shape"], int(v["pause"]), v["branch"]
        assert (sh, g, branch) not in detail
        detail[sh, g, branch] = v
        if branch == CANDIDATE:
            assert (
                v["quiet500"] == "1"
                and int(v["clips"]) == int(v["touch"]) == 0
                and float(v["min_nm"]) > 0
                and float(v["angle"]) < 0
            )
            if g < 30:
                check = paired[
                    sh,
                    0.9,
                    -1.3,
                    150 if sh == "step" else 250,
                    g,
                    1,
                    150 if sh == "step" else 250,
                ]
                assert abs(float(v["error"]) - float(check["error"])) < 1e-8
        elif g < 30:
            assert v["outcome"] == "attitude_reject" and not v["error"]
    for sh in ["step", "smooth", "all"]:
        keys = [(k[0], k[4]) for k in cases("failure") if sh == "all" or k[0] == sh]
        prior = [detail[a, g, "forecast"] for a, g in keys]
        new = [detail[a, g, CANDIDATE] for a, g in keys]
        r = report[sh + "_failures"] = dict(
            n=len(keys),
            angle_mae_max=avg_max([abs(float(v["error"])) for v in new]),
            min_nm=min(float(v["min_nm"]) for v in new),
            max_xy=max(float(v["peak_xy_m"]) for v in new),
        )
        for field in [
            "peak",
            "early_peak",
            "peak20",
            "early_peak20",
            "all_max",
            "early_all_max",
        ]:
            raw = [[float(v[field]) for v in d] for d in (prior, new)]
            r[field] = dict(
                old=avg_max(raw[0]),
                new=avg_max(raw[1]),
                increases=int(np.sum(np.array(raw[1]) > raw[0])),
            )
        if sh == "all":
            common = []
            for a, b in zip(prior, new):
                with (
                    np.load(OUT / "focus" / a["record"]) as x,
                    np.load(OUT / "focus" / b["record"]) as y,
                ):
                    for k in ("before", "after"):
                        np.testing.assert_array_equal(x[k], y[k])
                    m = len(x["normal"])
                    np.testing.assert_array_equal(
                        x["accepted"], y["accepted"][: len(x["cmd"])]
                    )
                    common.append([max(z["normal"][:m, 2]) for z in [x, y]])
            r["old_stop_truncated"] = [avg_max(x) for x in np.transpose(common)]
    for mode, n in [("chains", 15), ("stress", 36)]:
        d = rows(OUT / "chains" / f"{mode}.csv")
        assert len(d) == n and all(
            v["outcome"] == "complete"
            and v["stop_ok"] != "0"
            and int(v["clips"]) == int(v["touch"]) == 0
            for v in d
        )
        report[mode] = dict(**counts(d), pre=sum(int(v["pre"]) for v in d))
    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


if __name__ == "__main__":
    target = ROOT / ("evidence/brake_audit.json" if BRAKE else "evidence/audit.json")
    assert len(sys.argv) == (3 if BRAKE else 2)
    body = audit()
    if sys.argv[1:2] == ["--save"]:
        with target.open("x") as f:
            f.write(body)
    elif sys.argv[1:2] == ["--check"]:
        assert body == target.read_text()
        print("All paired audits reproduced. G05 remains deferred.")
    else:
        raise SystemExit("--save or --check")
