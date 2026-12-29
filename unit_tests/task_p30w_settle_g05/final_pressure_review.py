"""Reconcile distinct pressure inputs including missing/aborted predecessors and duplicated controls."""

from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import sys
import numpy as np
from support_memory import inputs, tests, unexposed
from review import (
    ROOT,
    BASE,
    RAW_KEY,
    key,
    rows,
    check,
    select,
    load_trace,
    packet,
    check_raw,
    raw_stats,
    pressure_data,
    pressure_report,
    load_stats,
    raw_compare,
)
from measure import tl
from pressure_review import combine, check_requests, FATAL
from repeat import compare

RAW = BASE / "centered"
FRESH = BASE / "centered_new"
RESERVE = "ValueError('proportional turn exceeds wheel reserve')"
NUMS = "error peak_xy end_xy_m cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n cycle_all_n restart_480_ns pre_peak final_peak"


def keys(name):
    return [(*k[:5], k[-1]) for k in inputs(name)]


def source(path, name, version="Centered"):
    data = rows(path / (name + ".csv"))
    check(
        all(r["group"] == name and r["controller"] == version for r in data),
        "pressure source",
    )
    return select(data, RAW_KEY, keys(name))


def compare_source(r, old=None):
    if old is None:
        check_raw(r, expected="Centered")
        return False
    check(key(r, RAW_KEY) == key(old, RAW_KEY), "key mismatch")
    if old["status"] in FATAL | {RESERVE}:
        check(
            not any(
                old.get(k)
                for k in (
                    "accepted_sha",
                    "cmd_sha",
                    "error",
                    "clips",
                    "cycle_wz",
                    "quiet500",
                )
            ),
            "aborted run with scores",
        )
        check_raw(r, expected="Centered")
        return False
    check(old["status"] in ("ok", "limit_or_stop"), "unexplained old status")
    check_raw(r, old, "Centered")
    return True


def duplicates(a, b):
    n = combine(dict(a), b)
    check(n == len(set(a) & set(b)), "overlap")
    return n


def episode(r, sensed, guarded, unseen):
    x = dict(zip(RAW_KEY.split(), key(r, RAW_KEY), strict=True), unseen=int(unseen))
    for label, t in [("sensed", sensed), ("guarded", guarded), ("centered", r)]:
        x[label + "_status"] = t["status"] if t else ""
        x.update({label + "_" + k: (t.get(k, "") if t else "") for k in NUMS.split()})
    x.update(
        {
            k: r[k]
            for k in (
                "cmd_sha",
                "accepted_sha",
                "gain_sha",
                "quiet500",
                "clips",
                "pre",
                "wheel",
                "exceeds_rate",
            )
        }
    )
    return x


def trajectory(folder, name):
    a = load_trace(folder / name)
    f = load_stats(a)
    start = 40 * int(a["start"])
    early = a["normal"][start : start + 960]
    check(early.shape == (960, 4), "early coverage")
    f.update(
        early_20ms_by_wheel=[
            np.convolve(v, np.ones(40) * 0.025, "valid").max() for v in early.T
        ],
        early_peak_by_wheel=early.max(axis=0).tolist(),
        early_ns_by_wheel=(early.sum(axis=0) * 0.0005).tolist(),
    )
    return a, f


def loads():
    out = {}
    table = []
    for label, path, name in [
        ("Contact", ROOT / "reference", "direct.npz"),
        ("Centered", RAW, "step_0.9_-1.3_150_2.npz"),
    ]:
        a, f = trajectory(path, name)
        if label == "Contact":
            base = a
        else:
            for n in ("request", "reference", "accepted"):
                check(np.array_equal(a[n], base[n]), n + " changed")
            check(
                np.array_equal(a["mit"][:, :, 3:], base["mit"][:, :, 3:]),
                "gain or physical limit changed",
            )
        out[label] = f
        for i, axis in enumerate(["FL", "FR", "RL", "RR"]):
            table.append(
                dict(
                    controller=label,
                    wheel=axis,
                    peak_N=f["wheel_peaks"][i],
                    mean20_max_N=f["wheel_means_20ms"][i],
                    impulse_Ns=a["normal"][:, i].sum() * 0.0005,
                    early_peak_N=f["early_peak_by_wheel"][i],
                    early_mean20_max_N=f["early_20ms_by_wheel"][i],
                    early_impulse_Ns=f["early_ns_by_wheel"][i],
                )
            )
    for n in (
        "early_peak",
        "early_20ms",
        "early_ns",
        "left_rear_peak",
        "left_rear_20ms",
        "all_peak",
        "all_20ms",
    ):
        check(out["Contact"][n] > out["Centered"][n], ("critical load", n))
    return out, table


def earlier_runs():
    _, sensed = pressure_data(BASE / "sensed", "Sensed")
    for label, folder in [
        ("expanded", "sensed_left"),
        ("distinct", "sensed"),
        ("unused", "sensed_blind"),
    ]:
        combine(sensed, source(BASE / folder, label, "Sensed"))
    guarded = {}
    for label in tests:
        combine(guarded, source(BASE / "guarded", label, "SupportTurn"))
    before = source(ROOT / "anchored", "neighborhood", "Anchored")
    fail = [r for r in before.values() if r["status"] != "ok"]
    check(
        len(fail) == 1
        and fail[0]["hits"] == "RL_hip_joint"
        and int(fail[0]["clips"]) == 6,
        "earlier hip counterexample",
    )
    check(len(sensed) == 7311 and len(guarded) == 7783, "historical coverage")
    return sensed, guarded


def reference_failure(a):
    bad = [r for r in a.values() if r["status"] != "ok"]
    return dict(
        attempted=len(a),
        failed=len(bad),
        rejections=dict(Counter(r["status"] for r in bad)),
    )


def replay(folder, workers):
    import pressure_grid
    from support_memory import Centered

    pressure_grid.RawTurn = Centered
    folder.mkdir(parents=True, exist_ok=False)
    runs = source(RAW, "overview")
    summaries = source(RAW, "exposed")
    hashes = []
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(workers) as pool:
        t = Path(tmp)
        for label, lookup in [("overview", runs), ("exposed", summaries)]:
            for trial in pool.map(
                pressure_grid.one, [(t, label, k) for k in inputs(label)]
            ):
                k = tuple(map(str, key(trial, RAW_KEY)))
                check(
                    {x: str(y) for x, y in trial.items()} == lookup[k],
                    ("repeated pressure summary", k),
                )
                if label == "overview":
                    filename = "_".join(k[:5]) + ".npz"
                    hashes.append(compare(t / filename, RAW / filename))
                    packet(lookup[k], load_trace(t / filename))
    tl.table(folder / "repeat.csv", hashes)
    tl.table(folder / "exposed.csv", list(summaries.values()))
    print(
        "matched",
        len(hashes),
        "full trajectories and",
        len(summaries),
        "earlier counterexamples",
    )


def replay_stats(folder=BASE / "centered_repeat"):
    traces = source(RAW, "overview")
    data = select(
        rows(folder / "repeat.csv"),
        "name",
        [("_".join(k[:5]) + ".npz",) for k in traces],
    )
    steps = 0
    for (filename,), r in data.items():
        d = load_trace(RAW / filename)
        h = sha256()
        for k in sorted(d):
            h.update(k.encode())
            h.update(d[k].tobytes())
        check(
            h.hexdigest() == r["digest"] and len(d) == int(r["channels"]),
            "replay checksum",
        )
        check(
            len(d["body"]) == int(r["physical_steps"]) == 40 * int(r["ticks"]),
            "physical steps",
        )
        steps += len(d["body"])
    a = source(RAW, "exposed")
    b = source(folder, "exposed")
    check(len(a) == 40 and a == b, "rejected replay mismatch")
    return dict(traces=len(data), physical_steps=steps, counterexamples=len(a))


def checks(fresh=True):
    sensed, guarded = earlier_runs()
    result = pressure_report(RAW, "Centered")
    result["inherited"] = {
        k: reference_failure(a)
        for k, a in [("Sensed", sensed), ("SupportTurn", guarded)]
    }
    result["loads"], load_table = loads()
    current = {}
    stats = {}
    for name in (*tests, "exposed"):
        data = source(RAW, name)
        stats[name] = {"count": len(data), "duplicates": combine(current, data)}
    earlier = set(current)
    check(
        len(earlier) == 7783 and earlier == set(guarded) and not set(sensed) - earlier,
        "old membership",
    )
    if fresh:
        for label, n in [("extra", 75), ("extension", 0)]:
            data = source(FRESH, label)
            repeats = combine(current, data)
            check(repeats == n, "wrong overlap")
            stats[label] = {"count": len(data), "duplicates": repeats}
        ids = {tuple(map(str, (*k[:5], k[-1]))) for k in unexposed()}
        check(set(current) - earlier == ids and len(ids) == 648, "unseen inputs")
        result["new"] = raw_stats(r for k, r in current.items() if k in ids)
        result["repeat"] = replay_stats()
    result["membership"] = stats
    table = []
    for k, r in current.items():
        compare_source(r, guarded.get(k))
        if k in sensed:
            compare_source(r, sensed[k])
        check_requests(r)
        table.append(episode(r, sensed.get(k), guarded.get(k), k not in earlier))
    matched = {k: r for k, r in sensed.items() if r["status"] == "ok"}
    check(len(matched) == 7307, "inherited successes")
    result["versus_sensed"] = raw_compare(matched, current)
    result["development"] = raw_stats(r for k, r in current.items() if k in earlier)
    result["unique"] = raw_stats(current.values())
    result["by_sign"] = {
        str(z): raw_stats(r for k, r in current.items() if np.sign(float(k[2])) == z)
        for z in [-1, 1]
    }
    result["worst"] = {
        k: key(max(current.values(), key=lambda r: abs(float(r[k]))), RAW_KEY)
        for k in NUMS.split()
    }
    result["above_2"] = sum(abs(float(r["error"])) > 2 for r in current.values())
    result["above_1_3"] = sum(float(r["cycle_wz"]) > 1.3 for r in current.values())
    check(result["above_1_3"] > 0, "raw trials cannot be promoted")
    return result, table, load_table


if __name__ == "__main__":
    if sys.argv[1] == "check":
        result, a, b = checks(len(sys.argv) == 2)
        print(result["inherited"], result["unique"], len(a), len(b))
    else:
        replay(ROOT / sys.argv[1], int(sys.argv[2]))
