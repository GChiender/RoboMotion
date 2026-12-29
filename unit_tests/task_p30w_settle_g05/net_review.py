"""Independent identities and pairing for two different heading conventions."""

import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from review import (
    ROOT,
    BASE,
    check,
    finite,
    fingerprint,
    select,
    compare,
    check_case,
    close,
    rows,
    load_trace,
    key,
    SAME_KEY,
    spin_stats,
)
from heading_total import programs, turn
from measure import tl
from waypoint_grid import keys
from settle import ROOM
from core_v03.controller import DT
from reverse import DELAY
import sys

ID = "sign mu r n g m"


def sections(data):
    good = []
    bad = []
    for r in data:
        if r["status"] != "released":
            valid = False
        else:
            first, e, f, x, w = finite(
                r, "first_error short_error error cycle_wz cycle_psi_dot"
            )
            valid = (
                max(abs(first), abs(e), abs(f)) <= 2
                and 0 <= min(x, w) <= max(x, w) <= 1.3
                and int(r["zero_ticks"]) == 200
                and r["quiet500"] == r["short_quiet"] == "1"
                and not any(finite(r, "pre wheel clips cycle_over_ms cycle_psi_ms"))
            )
        check(r["failed"] == str(int(not valid)), "misclassified motion")
        (good if valid else bad).append(r)
    return good, bad


def coherent(r):
    good, bad = sections([r])
    check(len(good) == 1, "failed trajectory")
    s, mu, z, n, g, m = finite(r, ID)
    a, b, c, e, p, f, v, h, j = finite(
        r,
        "first_goal last_goal first_error gap_turn target_deg error integrated_deg internal_goal active_s",
    )
    close(
        [a, b, p],
        np.degrees([DT * n * z, DT * m * s * z, DT * z * (n + s * m)]),
        "target changed",
    )
    compare(
        r,
        restart_yaw=a + c + e,
        internal_goal=p - v,
        final_deg=p + f,
        relative_error=f - c - e,
        drift_after_1500_deg=f - float(r["short_error"]),
    )
    check(
        0 < j <= math.ceil((2 * abs(math.radians(h)) / 0.8 + 2.0) / DT) * DT
        and h * b > 0,
        "second stage duration or direction",
    )
    check(n * DT <= float(r["first_s"]) <= 4 * n * DT, "first stage duration")
    for name in "mit_hash request_sha prior_sha".split():
        fingerprint(r[name])
    first, peak, pre, last, demand, assigned = finite(
        r, "accepted_peak max_xy pre_peak final_peak demand allocated"
    )
    check(
        0 < first <= 0.8
        and 0 <= min(pre, last) <= max(pre, last) < 15
        and peak >= 0
        and demand >= 0
        and 0 <= assigned <= ROOM + 1.0e-10,
        "wheel and rate",
    )
    pks = finite(r, "fl_peak_n fr_peak_n rl_peak_n rr_peak_n")
    means = finite(r, "fl_mean20_n fr_mean20_n rl_mean20_n rr_mean20_n")
    check(
        all(0 <= av <= mx for av, mx in zip(means, pks, strict=True)), "load inequality"
    )
    compare(r, cycle_all_n=max(pks), cycle_rl_n=pks[2], cycle_rl_20n=means[2])
    if "pitch_projections" in r:
        q, v = finite(r, "pitch_projections max_pitch_adjustment")
        check(q >= 0 and v >= 0 and (q == 0) == (v <= 1e-10), "projection record")


def angle_values(a):
    gap = np.array([float(r["pause_deg"]) for r in a])
    relative = np.array([float(r["error"]) for r in a])
    total = relative + gap + [float(r["first_error"]) for r in a]
    return dict(
        cases=len(a),
        net_above_2=int((abs(total) > 2).sum()),
        relative_above_2=int((abs(relative) > 2).sum()),
        peak_abs_gap=max(abs(gap)),
        max_net_deg=max(abs(total)),
        mae_net_deg=np.mean(abs(total)),
        median_net_deg=np.median(abs(total)),
        p95_net_deg=np.quantile(abs(total), 0.95),
        max_relative_deg=max(abs(relative)),
    )


def waypoint_set():
    registry = {}
    groups = {}
    for name in ("phases", "distinct", "unused"):
        files = BASE / ("waypoint_extra" if name == "unused" else "waypoints")
        a = [r for f in sorted(files.glob(name + "_*.csv")) for r in rows(f)]
        block = select(a, SAME_KEY, keys(name))
        for r in a:
            check_case(r)
            check(r["failed"] == "0" and not r["problem"], "waypoint status")
        check(not (set(block) & set(registry)), "duplicate waypoint")
        registry.update(block)
        groups[name] = angle_values(a)
    n = 0
    for src in ("same_all", "same_phase"):
        for r in rows(ROOT / "balanced" / (src + ".csv")):
            if r["style"] == "waypoint":
                b = registry[key(r, SAME_KEY)]
                check(
                    all(b[k] == v for k, v in r.items()),
                    "changed earlier relative case",
                )
                n += 1
    check(n == 362, "earlier overlap")
    h = list(registry.values())
    groups.update(
        overlap=n,
        all=angle_values(h),
        relative=spin_stats(h),
        by_mu={
            mu: angle_values([r for r in h if r["mu"] == mu])
            for mu in ("0.5", "0.7", "0.9")
        },
    )
    return groups, registry


def summarize(data):
    s = spin_stats([{**r, "style": "net"} for r in data])
    s.update(
        worst_end_id=key(max(data, key=lambda r: abs(float(r["error"]))), ID),
        max_first_waypoint_deg=max(abs(float(r["first_error"])) for r in data),
        max_gap=max(abs(float(r["gap_turn"])) for r in data),
        max_sensor_estimate_error=max(
            abs(float(r["restart_yaw"]) - float(r["integrated_deg"])) for r in data
        ),
        max_accepted=max(float(r["accepted_peak"]) for r in data),
        pitch_adjusted=sum(int(r["pitch_projections"]) > 0 for r in data),
        peak_adjustment=max(float(r["max_pitch_adjustment"]) for r in data),
    )
    return s


def set_data(folder, label):
    data = [r for f in sorted(folder.glob(label + "_*.csv")) for r in rows(f)]
    block = select(data, ID, programs(label))
    for r in data:
        coherent(r)
    return block


def motion_pairs(earlier, after):
    paired = []
    for k, a in earlier.items():
        b = after[("1", *k[1:])]
        for n, v in [
            ("first_s", "first_s"),
            ("first_error", "first_error"),
            ("gap_turn", "pause_deg"),
        ]:
            close(float(b[n]), float(a[v]), "different onset")
        total = float(a["first_error"]) + float(a["pause_deg"]) + float(a["error"])
        paired.append(
            dict(zip(ID.split(), key(b, ID), strict=True))
            | dict(
                total_deg=b["target_deg"],
                first_error=b["first_error"],
                gap_turn=b["gap_turn"],
                prior_relative_error=a["error"],
                prior_net_error=total,
                current_net_error=b["error"],
                current_short_error=b["short_error"],
                current_relative_error=b["relative_error"],
                first_s=a["first_s"],
                prior_active_s=a["active_s"],
                current_active_s=b["active_s"],
                prior_max_xy=a["max_xy"],
                current_max_xy=b["max_xy"],
                prior_wz=a["cycle_wz"],
                current_wz=b["cycle_wz"],
                prior_heading=a["cycle_psi_dot"],
                current_heading=b["cycle_psi_dot"],
                prior_rl_n=a["cycle_rl_n"],
                current_rl_n=b["cycle_rl_n"],
                prior_rl20_n=a["cycle_rl_20n"],
                current_rl20_n=b["cycle_rl_20n"],
                **{
                    k: b[k]
                    for k in b
                    if k.endswith("_peak_n") or k.endswith("_mean20_n")
                },
            )
        )
    return paired


EXAMPLES = [
    (1, 0.9, -1.3, 150, 2, 150),
    (1, 0.9, -1.3, 150, 20, 150),
    (1, 0.9, -1.3, 150, 45, 150),
    (1, 0.5, 1.3, 150, 1, 150),
    (-1, 0.9, -1.3, 150, 1, 50),
    (-1, 0.9, 1.3, 150, 20, 50),
    (1, 0.7, 1.3, 186, 8, 150),
    (-1, 0.5, 1.3, 150, 45, 50),
    (1, 0.9, 1.3, 166, 14, 150),
]


def trace(r, d):
    from hashlib import sha256

    coherent(r)
    a, j, k = (int(d[n]) for n in ("waypoint", "start", "off"))
    t = len(d["request"])
    check(0 < a < j < k and j - a == int(r["g"]) and t - k == 200, "continuity")
    check(all(np.isfinite(x).all() for x in d.values()), "unobserved data")
    z = d["request"]
    p = d["body"]
    f = d["normal"]
    check(
        f.shape == (40 * t, 4) and p.shape == (40 * t, 10) and np.all(f >= 0),
        "substeps",
    )
    check(
        np.all(z[:a] == float(r["r"]))
        and not z[a:j].any()
        and not z[k:].any()
        and (z[j:k] * float(r["last_goal"]) > 0).all(),
        "command segments",
    )
    for n, x in [
        ("prior_sha", d["mit"][:j]),
        ("mit_hash", d["mit"]),
        ("request_sha", z),
    ]:
        check(sha256(x.tobytes()).hexdigest() == r[n], "wrong payload")
    prev = np.r_[0.0, d["accepted"][:-1]]
    close(d["accepted"], prev + np.clip(d["reference"] - prev, -0.1, 0.1), "slew")
    wm, x, y, z = p[:, 6:].T
    close((p[:, 6:] ** 2).sum(axis=1), 1.0, "norm")
    g = -np.stack(
        [2 * (x * z - wm * y), 2 * (y * z + wm * x), 1 - 2 * (x * x + y * y)], axis=1
    )
    close(p[29:-11:40, 3:6], d["gyro"][1:], "gyroscope time")
    close(g[29:-11:40], d["down"][1:], "gravity time")
    h = np.unwrap(np.arctan2(2 * (wm * z + x * y), 1.0 - 2 * (y * y + z * z)))
    close(np.exp(1j * h[39::40][:-1]), np.exp(1j * d["yaw"][1:]), "yaw from pose")
    phi = np.arctan2(-g[:, 1], -g[:, 2])
    rate = (p[:, 4] * np.sin(phi) + p[:, 5] * np.cos(phi)) / np.sqrt(1.0 - g[:, 0] ** 2)
    observed = d["gyro"][: j + 1]
    q = d["down"][: j + 1, 1:]
    om = -(q * observed[:, 1:]).sum(axis=1) / (q * q).sum(axis=1)
    integ = ((om[1:] + om[:-1]) * 0.5 * DT).sum() + DELAY * (om[-1] - om[0])
    yaw = np.degrees(np.unwrap(d["yaw"]) - d["yaw"][0])
    start = math.degrees(integ)
    end = np.median(yaw[-25:])
    compare(
        r,
        first_s=a * DT,
        active_s=(k - j) * DT,
        first_error=yaw[a] - float(r["first_goal"]),
        gap_turn=yaw[j] - yaw[a],
        restart_yaw=yaw[j],
        integrated_deg=start,
        final_deg=end,
        release_deg=yaw[k],
        short_error=np.median(yaw[k + 50 : k + 75]) - float(r["target_deg"]),
        pre_peak=abs(d["pre"]).max(),
        final_peak=abs(d["mit"][:, 12:, 1]).max(),
        clips=d["clips"].sum(),
        accepted_peak=abs(d["accepted"]).max(),
        cycle_wz=max(abs(p[:, 5])),
        cycle_psi_dot=max(abs(rate)),
        max_xy=np.linalg.norm(d["pos"][j:, :2] - d["pos"][j, :2], axis=1).max(),
    )
    for endtick in [k + 75, t]:
        tail = p[(endtick - 25) * 40 : endtick * 40]
        check(
            np.linalg.norm(tail[:, :3], axis=1).max() < 0.03
            and np.linalg.norm(tail[:, 3:6], axis=1).max() < 0.06,
            "settling",
        )
    for side, force in zip(("fl", "fr", "rl", "rr"), f.T, strict=True):
        avg = np.convolve(force, np.full(40, 0.025), "valid").max()
        compare(r, **{side + "_peak_n": force.max(), side + "_mean20_n": avg})


def repeat(dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as ex:
        items = list(ex.map(turn, EXAMPLES, [dest] * len(EXAMPLES)))
    tl.table(dest / "examples.csv", items)
    for r in rows(dest / "examples.csv"):
        trace(r, load_trace(dest / ("_".join(key(r, ID)) + ".npz")))
    print(len(items), "whole-route snapshots checked")


def report(folder=BASE / "net", new_folder=BASE / "net_new"):
    earlier, prior = waypoint_set()
    old = rows(BASE / "net_pilot/pilot_0000.csv")
    select(old, ID, programs("pilot"))
    ok, bad = sections(old)
    check(len(bad) == 1 and int(bad[0]["clips"]) == 2, "first clip")
    example = load_trace(BASE / "net_pilot" / ("_".join(key(bad[0], ID)) + ".npz"))
    check(example["clips"][372, 5] == 2 and example["clips"].sum() == 2, "wrong joint")
    all_rows = {}
    out = {"original_relative": earlier, "pilot_failures": len(bad)}
    for name in ("pilot", "reverse", "same", "new"):
        part = set_data(new_folder if name == "new" else folder, name)
        out[name] = summarize(list(part.values()))
        if name == "new":
            check(not set(part) & set(all_rows), "earlier use")
        for k, r in part.items():
            if k in all_rows:
                check(r == all_rows[k], "repeat differs")
            all_rows[k] = r
    out["unique"] = summarize(list(all_rows.values()))
    samples = rows(BASE / "net_examples/examples.csv")
    select(samples, ID, EXAMPLES)
    for item in samples:
        k = key(item, ID)
        check(item == all_rows[k], ("replay mismatch", k))
        trace(item, load_trace(BASE / "net_examples" / ("_".join(k) + ".npz")))
    out["exact_replays"] = len(samples)
    matched = motion_pairs(prior, all_rows)
    out["paired"] = {}
    for measure in (
        "net_error",
        "max_xy",
        "wz",
        "heading",
        "active_s",
        "rl_n",
        "rl20_n",
    ):
        before, after = [
            abs(np.array([float(r[which + "_" + measure]) for r in matched]))
            for which in ("prior", "current")
        ]
        out["paired"][measure] = dict(
            matches=len(matched),
            old_max=before.max(),
            new_max=after.max(),
            old_mean=before.mean(),
            new_mean=after.mean(),
            improved=int((before - after > 1.0e-7).sum()),
            increased=int((after - before > 1.0e-7).sum()),
        )
    return out, matched, list(all_rows.values())


if __name__ == "__main__":
    repeat(ROOT / sys.argv[1], int(sys.argv[2]))
