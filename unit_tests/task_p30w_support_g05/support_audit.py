"""Read-only acceptance calculation over paired simulation results."""

import csv
import sys
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "task_p30w_pre_g05" / "result"
ARCH = ROOT.parent / "task_p30w_core_v03" / "development/fade01"


def read(path, n=None):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if n is not None and len(rows) != n:
        raise ValueError((path, len(rows), n))
    return rows


def peak(rows, field):
    return max(abs(float(r[field])) for r in rows if r[field])


def counts(rows):
    complete = [r for r in rows if r["outcome"] == "complete"]
    return dict(
        n=len(rows),
        refused=len(rows) - len(complete),
        clipped_cases=sum(int(r["clips"]) > 0 for r in rows),
        clipped_steps=sum(int(r["clips"]) for r in rows),
        touches=sum(int(r.get("touch", r.get("wheel_limit", 0))) for r in rows),
        not_stopped=sum(r.get("stopped", r.get("stop_ok")) == "0" for r in complete),
    )


def adjacent(rows, key):
    groups = defaultdict(dict)
    for r in rows:
        k = tuple(
            r.get(s, "0.7" if s == "mu" else "150")
            for s in ("shape", "w", "sign", "n", "m", "mu")
        )
        i = int(r["pause"])
        if i in groups[k]:
            raise ValueError("repeated case")
        groups[k][i] = r[key]
    d = [
        (abs(float(v) - float(g[i - 1])), k, i)
        for k, g in groups.items()
        for i, v in g.items()
        if v and g.get(i - 1)
    ]
    return dict(
        count=len(d),
        worst=max(d),
        at75=max((x[0] for x in d if x[2] == 75), default=None),
    )


def summary(root):
    out = dict(
        decision="defer",
        training=False,
        hardware=False,
        stress={},
        edges={},
        precision={},
        scans={},
        source={},
    )
    for path in [
        "result",
        "second",
        "memory",
        "cross",
        "integral",
        "clock",
        "carrier",
        "lead",
    ]:
        chains = read(root / path / "chains.csv")
        stress = read(root / path / "stress.csv")
        for name in sorted({r["branch"] for r in stress}):
            case = [r for r in stress if r["branch"] == name]
            assert (
                len({(r["mu"], r["shape"], r["rate"]) for r in case}) == len(case) == 36
            )
            out["stress"][name] = counts(case)
            if name in ("base", "carrier", "tail"):
                low = [
                    r
                    for r in case
                    if r["mu"] == "0.9" and abs(float(r["rate"])) == 0.18
                ]
                out["stress"][name].update(
                    xy=peak(low, "peak_xy_m"),
                    tilt=peak(low, "peak_tilt_deg"),
                    low=counts(low),
                    end=peak(low, "end_error_deg"),
                    pre=sum(int(r["pre"]) for r in case),
                )
                for mu in (".5", ".7", ".9"):
                    z = [
                        r for r in chains if r["branch"] == name and r["mu"] == "0" + mu
                    ]
                    assert [r["event"] for r in z] == [
                        "D02",
                        "D04",
                        "D05",
                        "D06",
                        "D07",
                    ]
                    assert [r["source"] for r in z[-2:]] == ["incomplete"] * 2
                    out["source"][name + mu] = dict(
                        **counts(z),
                        pre=sum(int(r["pre"]) for r in z),
                        error600=[
                            round(float(r["err600"]), 5) if r["err600"] else None
                            for r in z
                        ],
                    )
    for tag in ("D02", "D04"):
        for mu in (0.5, 0.7, 0.9):
            with (
                np.load(OLD / f"pd/{tag}_{mu}_100.npz") as old,
                np.load(root / f"result/{tag}_{mu}_base.npz") as now,
            ):
                for key in old.files:
                    np.testing.assert_array_equal(now[key], old[key])
    for typ in ("phase", "original"):
        trials = read(ARCH / (typ + "_trials.csv"))
        for version in ("v035", "v037", "v038"):
            r = [x for x in trials if x["variant"] == version]
            out["scans"][version + "_" + typ] = adjacent(r, "second_deg")
    before = read(OLD / "整形重启差分.csv", 72)
    out["scans"]["smooth75_previous"] = peak(
        [r for r in before if r["pause"] == "75"], "final_deg"
    )
    for name, folder in [("tail", root), ("carrier", root / "carrier_scan")]:
        full = read(folder / "full.csv", 3612)
        out["scans"][name] = counts(full)
        for typ, n in [("original", 150), ("phase", 151)]:
            group = [r for r in full if (int(r["n"]) == 150) == (n == 150)]
            out["scans"][name + "_" + typ] = adjacent(group, "second_deg")
        boundary = read(folder / "boundary.csv", 280)
        out["scans"][name + "_boundary"] = counts(boundary)
        for shape in ("step", "smooth"):
            out["scans"][name + "_" + shape] = adjacent(
                [r for r in boundary if r["shape"] == shape], "second_deg"
            )
        read(folder / "fork.csv", 116 if name == "tail" else 60)
        prec = read(folder / "mids.csv", 240 if name == "tail" else 120)
        for label in sorted({r["branch"] for r in prec}):
            out["precision"][label] = {
                key: peak(
                    [r for r in prec if r["branch"] == label and r["mode"] == key],
                    "delta_deg",
                )
                for key in ("down", "up", "f32")
            }
        paired = read(folder / "edge_pair.csv", 576)
        for mu in ("0.7", "0.9"):
            ref = [r for r in paired if r["action"] == "base" and r["mu"] == mu]
            out["edges"][name + "-matched-base-" + mu] = counts(ref)
    for name, folder in [
        ("tail", root),
        ("release", root),
        ("carrier", root / "carrier_scan"),
        ("lead", root / "lead"),
    ]:
        events = read(folder / "edges.csv")
        for mu in ("0.7", "0.9"):
            edge = [r for r in events if r["branch"] == name and r["mu"] == mu]
            assert len(edge) == 96
            clean = [
                r
                for r in edge
                if int(r["clips"]) == 0
                and int(r["wheel_limit"]) == 0
                and r["stopped"] == "1"
            ]
            out["edges"][name + mu] = dict(
                **counts(edge),
                diff=adjacent(edge, "second_deg"),
                clean=adjacent(clean, "second_deg"),
            )
    for kind in ["step", "smooth"]:
        folder = root / "carrier_scan"
        for mode in ("as_is", "clear", "keep"):
            f = f"{kind}_carrier_{mode}.npz"
            with (
                np.load(folder / "failure" / f) as first,
                np.load(folder / "lead_check" / f) as second,
            ):
                for k in first.files:
                    np.testing.assert_array_equal(first[k], second[k])
        with (
            np.load(folder / "failure" / f"{kind}_carrier_keep.npz") as k,
            np.load(folder / "failure" / f"{kind}_carrier_clear.npz") as c,
        ):
            n = min(len(k["mit"]), len(c["mit"]))
            onset = np.flatnonzero((k["mit"][:n] != c["mit"][:n]).any(axis=(1, 2)))[0]
            assert onset == 24
    return out


if __name__ == "__main__":
    out = summary(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
    if "--check" in sys.argv:
        assert json.loads(json.dumps(out)) == json.loads(
            (ROOT / "summary.json").read_text()
        )
        print("verified offline report, archived arrays and failure replays")
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
