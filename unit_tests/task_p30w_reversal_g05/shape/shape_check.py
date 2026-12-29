"""Compare final implementation against the exploratory yaw_nominal and frozen baseline."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import sys
import numpy as np
from fixed_cases import rows, schedule, ZERO, tl
from check_grid import warm
from drift import Drift
from baseline.short_history import observe
from scan_join import finish

ROOT = Path(__file__).resolve().parent
PRE = ROOT.parent.parent / "task_p30w_short_g05/brake"


def group(job):
    mu, gap0 = job
    w = warm(mu, schedule("smooth", -1.3, 250, 0, 1, 250)[0], Drift)
    out = []
    for g in range(1, gap0 + 5):
        w.step(ZERO)
        if g < gap0:
            continue
        a, b, d = schedule("smooth", -1.3, 250, g, 1, 250)
        detailed = mu == 0.9 and g <= 16
        r = (observe if detailed else finish)(deepcopy(w), b, d)
        assert r["stopped"] == 1 and r["wheel_limit"] == r["clips"] == 0
        assert not r["ref_change_deg"]
        out.append(dict(mu=mu, gap=g, **r))
    return out


def main(dst):
    expected = {
        (float(v["mu"]), int(v["gap"])): v
        for v in rows(ROOT / "seam.csv")
        if v["tag"] == "yaw_nominal"
    }
    base = {
        (float(v["mu"]), int(v["pause"])): v
        for v in rows(PRE / "seam.csv")
        if v["shape"] == "smooth"
    }
    with ProcessPoolExecutor(max_workers=8) as pool:
        data = [
            r
            for sub in pool.map(
                group, ((mu, gap) for mu in (0.5, 0.7, 0.9) for gap in range(1, 46, 5))
            )
            for r in sub
        ]
    assert len(data) == len(expected) == len(base) == 135
    improved = 0
    for row in data:
        key = (row["mu"], row["gap"])
        for k, v in expected[key].items():
            if k != "tag":
                assert v == ("" if row[k] is None else str(row[k])), (key, k, v, row[k])
        prior = float(base[key]["peak_xy_m"])
        assert row["peak_xy_m"] <= prior
        improved += row["peak_xy_m"] < prior
    tl.table(
        dst / "checked.csv",
        [{k: r[k] for k in expected[(0.9, 1)] if k != "tag"} for r in data],
    )
    print(
        "Finished",
        len(data),
        "cases, improved",
        improved,
        "unchanged",
        len(data) - improved,
    )
    detail = [v for v in data if v["mu"] == 0.9 and v["gap"] <= 16]
    old = [v for v in rows(ROOT / "feedback.csv") if v["tag"] == "base"]
    assert len(old) == len(detail) == 16
    for a, b in zip(old, detail):
        assert float(a["rl_peak480_n"]) == b["rl_peak480_n"]
    tl.table(dst / "detail.csv", detail)
    for gaps in [[4, 6, *range(10, 17)], range(1, 17)]:
        print("Group", len(gaps))
        for k in [
            "peak_xy_m",
            "error",
            "rl_peak480_n",
            "rl_peak_full_n",
            "min_margin_nm",
        ]:
            a, b = [
                [abs(float(x[k])) for i, x in enumerate(v, 1) if i in gaps]
                for v in (old, detail)
            ]
            print(
                k,
                "before",
                min(a),
                np.mean(a),
                max(a),
                "after",
                min(b),
                np.mean(b),
                max(b),
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
