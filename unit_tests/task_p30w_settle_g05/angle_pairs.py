"""Independent generalization check for the fixed, single-turn terminal rule."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from hashlib import sha256
from pathlib import Path
import argparse, json
import numpy as np
from short_forecast import INPUTS, CONDITIONS, DT, run_one, score
from fine_heading import record
from review import BASE, ROOT, check, close, rows, fingerprint
from measure import tl

OUT = BASE / "single-generalization"
BLOCK = 24


def selection():
    a = list(
        product(
            CONDITIONS, (x / 100 for x in range(52, 89, 4)), (-61, -60, -59, 59, 60, 61)
        )
    )
    check(
        len(a) == len(set(a)) == 480 and not set(a) & set(INPUTS),
        "supplemental combinations",
    )
    return a


def plan():
    return dict(
        size=len(selection()),
        block=BLOCK,
        inputs=sha256(repr(selection()).encode()).hexdigest(),
        source={
            name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "angle_pairs.py",
                "short_forecast.py",
                "fine_heading.py",
                "from_stand.py",
                "imu_quadrature.py",
                "delay_check.py",
            )
        },
    )


def paired(key):
    old = record(("original", *key))
    new = run_one(key)
    r = dict(label=key[0], mu=key[1], target=key[2], held=new["held"])
    shared = set(old) & set(new) - set(r)
    for f in sorted(shared):
        r["old_" + f] = old[f]
        r["new_" + f] = new[f]
    inspect(r)
    return r


def inspect(r):
    a, b = [
        {f[len(prefix) :]: v for f, v in r.items() if f.startswith(prefix)}
        for prefix in ("old_", "new_")
    ]
    check(
        set(a) == set(b) and a["status"] == b["status"] == "released", "missing fields"
    )
    for each in (a, b):
        fingerprint(each["sha"])
        close(
            float(each["final_deg"]) - float(r["target"]),
            float(each["error_deg"]),
            "end angle",
        )
        close(
            float(each["late_deg"]) - float(each["error_deg"]),
            float(each["slow_shift"]),
            "late angle",
        )
        for f, x in score(each).items():
            close(float(each[f]), x, "angle status")
    held = int(r["held"])
    check(held in (0, 1) and (a["sha"] != b["sha"]) == bool(held), "extra command")
    close(float(b["active_s"]) - float(a["active_s"]), DT * held, "changed duration")
    check(held or a == b, "changed motion without extra tick")


def pair_summary(a, name):
    check(len(a) > 0, "empty case")
    w = lambda f: np.array([float(r[f]) for r in a])
    out = dict(group=name, n=len(a), held=sum(int(r["held"]) for r in a))
    for p in ("old_", "new_"):
        for f in ("within_one", "within_two"):
            out[p + f] = int(w(p + f).sum())
        for f in (
            "worst",
            "short_deg",
            "error_deg",
            "late_deg",
            "peak_wz",
            "peak_heading",
            "peak_wheel",
            "rl_20n",
            "rl_n",
            "all_n",
            "max_xy",
        ):
            v = abs(w(p + f))
            out[p + f] = v.max()
            if f == "worst":
                out[p + "mae_worst"] = v.mean()
    change = w("new_worst") - w("old_worst")
    return dict(
        **out,
        improved=int(sum(change < -1e-10)),
        worse=int(sum(change > 1e-10)),
        new_over1=int(sum(w("new_within_one") < w("old_within_one"))),
        new_over2=int(sum(w("new_within_two") < w("old_within_two"))),
    )


def results(path):
    check(plan() == json.loads((path / "plan.json").read_text()), "changed method")
    a = []
    expected = selection()
    files = sorted(path.glob("part-*.csv"))
    check(
        len(files) * BLOCK == len(expected) and not list(path.glob("*.partial")),
        "blocks",
    )
    for f in files:
        a.extend(rows(f))
    check(
        [(r["label"], float(r["mu"]), int(r["target"])) for r in a] == expected,
        "ordering",
    )
    for r in a:
        inspect(r)
    return a, [
        pair_summary(a, "all"),
        *[
            pair_summary([r for r in a if abs(int(r["target"])) == n], str(n))
            for n in (59, 60, 61)
        ],
        *[
            pair_summary([r for r in a if int(r["target"]) == n], f"signed_{n}")
            for n in (-61, -60, -59, 59, 60, 61)
        ],
    ]


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 31))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.resume:
        check(plan() == json.loads((OUT / "plan.json").read_text()), "resume mismatch")
    else:
        OUT.mkdir(exist_ok=False)
        tl.dump(OUT / "plan.json", plan())
    tests = selection()
    with ProcessPoolExecutor(args.workers) as pool:
        for i in range(0, len(tests), BLOCK):
            f = OUT / f"part-{i:04d}.csv"
            if not f.exists():
                a = list(pool.map(paired, tests[i : i + BLOCK]))
                t = f.with_suffix(".partial")
                tl.table(t, a)
                t.rename(f)
            print(i + BLOCK, "paired runs", flush=True)
    a, s = results(OUT)
    tl.table(OUT / "summary.csv", s)
    print(
        [
            (
                r["group"],
                r["n"],
                r["old_within_one"],
                r["new_within_one"],
                r["new_within_two"],
            )
            for r in s
        ]
    )


if __name__ == "__main__":
    main()
