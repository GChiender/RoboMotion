"""Audit of the raw same-direction restarts, separately from bounded angles."""

from collections import Counter
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from review import (
    BASE,
    ROOT,
    RAW_KEY,
    key,
    rows,
    schedule,
    check,
    check_raw,
    load_trace,
    packet,
    raw_stats,
    select,
    pressure_data,
    load_stats,
    close,
)
from measure import tl
from bilateral import grid_for

FATAL = {
    "ValueError('no wheel margin')",
    "ValueError('invalid mode or request')",
    "non-wheel contact FL_thigh_1",
    "non-wheel contact RR_thigh_3",
}
FIELDS = "cmd_sha ref_sha accepted_sha gain_sha"


def counts(data):
    bad = [r for r in data if r["status"] != "ok"]
    for r in bad:
        check(r["status"] in FATAL | {"limit_or_stop"}, "unknown failure")
        check(
            (r["status"] in FATAL) == (not r.get("accepted_sha")),
            "missing partial metrics",
        )
    return dict(
        count=len(data),
        complete=len(data) - len(bad),
        failed=len(bad),
        failed_without_trace=sum(not r.get("accepted_sha") for r in bad),
        failures_by_mu=dict(Counter(r["mu"] for r in bad)),
        failures_by_type=dict(Counter(r["status"] for r in bad)),
    )


def check_requests(r):
    a, b, _ = schedule(
        r["shape"], float(r["r"]), int(r["n"]), int(r["pause"]), 1, int(r["m"])
    )
    history = np.r_[a, b]
    # Reconstruct the scalar slew using a separate implementation.
    accepted = np.zeros_like(history)
    v = 0.0
    for i, w in enumerate(history):
        v += min(max(float(w) - v, -0.1), 0.1)
        accepted[i] = v
    check(
        sha256(history.tobytes()).hexdigest() == r["cmd_sha"] == r["ref_sha"],
        "request/reference changed",
    )
    check(
        sha256(accepted.tobytes()).hexdigest() == r["accepted_sha"],
        "accepted speed changed",
    )


def compare_pair(cur, old):
    check(key(cur, RAW_KEY) == key(old, RAW_KEY), "mismatched scenario")
    check(old["status"] in FATAL | {"ok", "limit_or_stop"}, "unknown old result")
    partial = old["status"] in FATAL
    check(partial == (not old.get("accepted_sha")), "invalid evidence")
    check_raw(cur, None if partial else old, "Sensed")
    check_requests(cur)


def combine(reg, block):
    repeated = 0
    for k, r in block.items():
        if k in reg:
            a = reg[k]
            check(
                a.keys() == r.keys() and all(a[x] == r[x] for x in a if x != "group"),
                "repeat differs",
            )
            repeated += 1
        else:
            reg[k] = r
    return repeated


def read(folder, label, controller):
    data = rows(folder / (label + ".csv"))
    check(
        all(r["group"] == label and r["controller"] == controller for r in data),
        "wrong source",
    )
    return select(data, RAW_KEY, [(*k[:5], k[-1]) for k in grid_for(label)])


def repeat(dest, workers):
    import pressure_grid
    from repeat import compare
    from sensed_return import Sensed
    from motion_entry import inputs

    pressure_grid.RawTurn = Sensed
    dest.mkdir(parents=True, exist_ok=False)
    primary = read(BASE / "sensed", "overview", "Sensed")
    affected = {key(r, RAW_KEY): r for r in rows(ROOT / "sensed_test/high_return.csv")}
    check(
        set(affected)
        == {tuple(map(str, (*k[:5], k[-1]))) for k in inputs("high_return")},
        "high gyro keys",
    )
    totals = []
    with TemporaryDirectory() as directory, ProcessPoolExecutor(workers) as pool:
        tmp = Path(directory)
        for name, source in [("overview", primary), ("high_return", affected)]:
            for r in pool.map(
                pressure_grid.one, [(tmp, name, k) for k in inputs(name)]
            ):
                k = tuple(map(str, key(r, RAW_KEY)))
                check(
                    source[k] == {x: str(n) for x, n in r.items()},
                    ("pressure repeat", k),
                )
                if name == "overview":
                    filename = "_".join(k[:5]) + ".npz"
                    totals.append(compare(tmp / filename, BASE / "sensed" / filename))
                    packet(source[k], load_trace(tmp / filename))
    tl.table(dest / "repeat.csv", totals)
    tl.table(dest / "high_return.csv", list(affected.values()))
    print(len(totals), "full traces matched plus", len(affected), "restart summaries")


def repeat_stats():
    folder = BASE / "sensed_repeat"
    full = read(BASE / "sensed", "overview", "Sensed")
    report = select(
        rows(folder / "repeat.csv"), "name", [("_".join(k[:5]) + ".npz",) for k in full]
    )
    steps = 0
    for (name,), r in report.items():
        d = load_trace(BASE / "sensed" / name)
        h = sha256()
        for k in sorted(d):
            h.update(k.encode())
            h.update(d[k].tobytes())
        check(
            h.hexdigest() == r["digest"] and len(d) == int(r["channels"]),
            "repeat digest",
        )
        check(
            len(d["body"]) == int(r["physical_steps"]) == 40 * int(r["ticks"]),
            "repeat steps",
        )
        steps += len(d["body"])
    table = rows(folder / "high_return.csv")
    check(
        len(table) == 53 and table == rows(ROOT / "sensed_test/high_return.csv"),
        "gyro repeat",
    )
    return dict(trace_count=len(report), steps=steps, gyro_count=len(table))


def checks():
    _, register = pressure_data(BASE / "sensed", "Sensed")
    _, firm = pressure_data(BASE / "firm", "Firm")
    result = {}
    for k, r in register.items():
        compare_pair(r, firm[k])
    result["right_identical"] = sum(
        all(r[n] == firm[k][n] for n in r if n not in ("group", "controller"))
        for k, r in register.items()
        if float(k[2]) < 0
    )
    result["right_count"] = sum(float(k[2]) < 0 for k in register)
    entries = []
    for label, orig, new, mid in [
        ("distinct", BASE / "firm", BASE / "sensed", ROOT / "native_phase"),
        ("expanded", ROOT / "native_left", BASE / "sensed_left", ROOT / "native_phase"),
        ("unused", None, BASE / "sensed_blind", None),
    ]:
        data = read(new, label, "Sensed")
        earlier = [
            read(d, label, name) for d, name in ((orig, "Firm"), (mid, "Native")) if d
        ]
        section = {}
        for i, t in enumerate(earlier):
            section[("Firm", "Native")[i]] = counts(list(t.values()))
            for k, r in data.items():
                compare_pair(r, t[k])
        for k, r in data.items():
            if label == "unused" and r["status"] != "ok":
                check(
                    r["status"] in FATAL
                    and not any(
                        r.get(f)
                        for f in [
                            "pre_peak",
                            "error",
                            "final_peak",
                            "cycle_wz",
                            "cmd_sha",
                        ]
                    ),
                    "failed records cannot have scores",
                )
            else:
                check_raw(r, expected="Sensed")
                check_requests(r)
            entries.append(
                dict(
                    group=label,
                    **dict(zip(RAW_KEY.split(), k, strict=True)),
                    firm=earlier[0][k]["status"] if orig else "",
                    native=earlier[1][k]["status"] if mid else "",
                    sensed=r["status"],
                    **{
                        n: r.get(n, "")
                        for n in "pre_peak final_peak cycle_wz cycle_psi_dot error peak_xy cycle_rl_n cycle_rl_20n".split()
                    },
                )
            )
        section["attempts"] = counts(list(data.values()))
        good = {k: r for k, r in data.items() if r["status"] == "ok"}
        check(
            len(data) - len(good) == (4 if label == "unused" else 0),
            "unexpected failed restarts",
        )
        section["Sensed"] = raw_stats(good.values())
        section["repeated"] = combine(register, good)
        result[label] = section
    result["unique"] = raw_stats(register.values())
    result["by_sign"] = {
        str(z): raw_stats(
            r for k, r in register.items() if int(np.sign(float(k[2]))) == z
        )
        for z in (-1, 1)
    }
    result["repeat"] = repeat_stats()
    gyro = rows(BASE / "sensed_repeat/high_return.csv")
    for r in gyro:
        check(
            combine(register, {key(r, RAW_KEY): r}) == 1, "missing high rate evidence"
        )
    result["critical"] = {}
    for label, path in [
        ("Contact", ROOT / "reference/direct.npz"),
        ("Sensed", BASE / "sensed/step_0.9_-1.3_150_2.npz"),
    ]:
        d = load_trace(path)
        q = load_stats(d)
        j = int(d["start"]) * 40
        early = d["normal"][j : j + 960]
        q.update(
            early_20ms_by_wheel=[
                np.convolve(v, np.ones(40) * 0.025, "valid").max() for v in early.T
            ],
            early_peak_by_wheel=early.max(axis=0).tolist(),
            early_ns_by_wheel=(early.sum(axis=0) * 0.0005).tolist(),
        )
        if label == "Contact":
            old = d
        else:
            for name in ("request", "reference", "accepted"):
                check(np.array_equal(old[name], d[name]), name)
            check(np.array_equal(old["mit"][:, :, 3:], d["mit"][:, :, 3:]), "gain")
        result["critical"][label] = q
    return result, entries


if __name__ == "__main__":
    repeat(ROOT / sys.argv[1], int(sys.argv[2]))
