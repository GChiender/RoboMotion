"""Compare 200 Hz against all prior 50 Hz variants. Keep each unsuccessful rollout."""

import sys
import numpy as np
from review import BASE, ROOT, key, select, check, close, rows, RAW_KEY
from net_review import ID, sections, waypoint_set, motion_pairs, summarize
from net_final_review import (
    join,
    single_set,
    first,
    pair_stats,
    detail,
    original_cases,
    allticks,
)
from route_probe import check_end
from route_conditions import verify as old_conditions
from full_imu import grids
from fine_conditions import checks, verify_imu
import bounded_pairs as bp

BASIC = ("pilot", "side", "reverse", "same")
EXTRA = ("around", "supplement")


def audit_grid():
    basic = set().union(*(grids(g) for g in BASIC))
    expanded = basic.union(*(grids(g) for g in EXTRA))
    new = set(grids("new"))
    check(not new & expanded and len(new) == 640 and len(basic) == 8668, "wrong scope")
    check(not set(grids("focus")) - expanded, "missing pilot trace")
    return dict(
        base=len(basic),
        extended=len(expanded),
        new=len(new),
        around=len(grids("around")),
        repeats=sum(len(grids(g)) for g in (*BASIC, *EXTRA)) - len(expanded),
    )


def get(folder, label):
    records = [r for file in sorted(folder.glob(label + "_*.csv")) for r in rows(file)]
    block = select(records, ID, grids(label))
    good, bad = sections(records)
    check(not bad, ("200 Hz failures", label, len(bad), [key(r, ID) for r in bad[:8]]))
    for r in good:
        verify_imu(r)
    return block, summarize(good)


def compare(coarse, fine):
    check(fine.keys() == coarse.keys(), "unequal input sets")
    table = []
    for k, a in coarse.items():
        b = fine[k]
        check(k == key(a, ID) == key(b, ID) and b["failed"] == "0", "mismatched motion")
        check(a["status"] == b["status"] == "released", "missing comparison")
        for item in ("first_goal", "last_goal", "target_deg"):
            check(a[item] == b[item], "target drift")
        d = dict(zip(ID.split(), k, strict=True))
        for tag, x in (("before", a), ("after", b)):
            d.update(
                {
                    tag + "_" + f: x[f]
                    for f in "failed first_s active_s first_error gap_turn error short_error max_xy cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n clips quiet500".split()
                }
            )
            d[tag + "_onset_bias"] = float(x["integrated_deg"]) - float(
                x["restart_yaw"]
            )
        d["ref_deg"] = a["target_deg"]
        d["early_shift"] = round((float(b["first_s"]) - float(a["first_s"])) / 0.02)
        d["final_shift"] = round((float(b["active_s"]) - float(a["active_s"])) / 0.02)
        if not d["early_shift"]:
            check(a["prior_sha"] == b["prior_sha"], "changed prefix")
        table.append(d)
    out = dict(
        count=len(table),
        before_failed=sum(int(r["before_failed"]) for r in table),
        changed_start=sum(bool(r["early_shift"]) for r in table),
        max_start_shift=max(abs(r["early_shift"]) for r in table),
        prior_failed=[k for k, x in coarse.items() if x["failed"] == "1"],
    )
    for field in (
        "first_error",
        "error",
        "short_error",
        "max_xy",
        "cycle_rl_n",
        "cycle_rl_20n",
        "onset_bias",
    ):
        a, b = [
            abs(np.array([float(r[t + "_" + field]) for r in table]))
            for t in ("before", "after")
        ]
        out[field] = dict(
            previous_max=a.max(),
            present_max=b.max(),
            previous_mean=a.mean(),
            present_mean=b.mean(),
            improved=int((a > b + 1e-7).sum()),
            worsened=int((b > a + 1e-7).sum()),
        )
    return out, table


def variants(fine, old):
    baseline, _ = single_set(BASE / "net", ("pilot", "reverse", "same"), True)
    half, _ = single_set(BASE / "ticks", BASIC, True)
    original, _ = single_set(BASE / "stop", BASIC, True)
    raw = rows(ROOT / "net_adjacent/results.csv")
    for rule in ("Approach", "Stop"):
        side = select(
            [
                {k: q for k, q in r.items() if k != "rule"}
                for r in raw
                if r["rule"] == rule
            ],
            ID,
            grids("side"),
        )
        sections(list(side.values()))
        if rule == "Approach":
            join(baseline, side)
        else:
            check(all(original[k] == a for k, a in side.items()), "adjacent repeat")
    check(
        all(baseline[k] == a for k, a in original_cases(BASE / "net_examples").items()),
        "initial trace",
    )
    check(len(baseline) == len(half) == len(original) == 8668, "legacy coverage")
    out = dict(
        initial_clip=first(),
        end_check=check_end(BASE / "stop_trace", original, old),
        terminal=allticks(),
        environment=old_conditions(BASE / "stop_conditions", original),
    )
    more = select(
        [
            r
            for p in sorted((BASE / "bounded_pairs").glob("pair_*.csv"))
            for r in rows(p)
        ],
        ID,
        grids("supplement"),
    )
    sections(list(more.values()))
    table = []
    for name, arm in (
        ("approach", baseline),
        ("ticks", half),
        ("stop", original),
        ("stop_supplement", more),
    ):
        check(arm.keys() <= fine.keys(), "missing controller trial")
        out[name], pairs = compare(arm, {k: fine[k] for k in arm})
        table.extend(dict(variant=name, **r) for r in pairs)
    return out, table, original


def relative_pairs(old, original, fine):
    # The original 50 Hz prefix is identical to the old first leg and gap.
    # With 200 Hz the first passage may move. Recompute each yaw independently.
    p = motion_pairs(old, original)
    current = []
    for r in p:
        k = key(r, ID)
        b = fine[k]
        entry = {
            **r,
            "prior_first_s": r["first_s"],
            "prior_first_error": r["first_error"],
            "prior_gap_turn": r["gap_turn"],
        }
        for f in ("first_s", "first_error", "gap_turn"):
            entry[f] = b[f]
        for f, n in [
            ("net_error", "error"),
            ("short_error", "short_error"),
            ("relative_error", "relative_error"),
            ("active_s", "active_s"),
            ("max_xy", "max_xy"),
            ("wz", "cycle_wz"),
            ("heading", "cycle_psi_dot"),
            ("rl_n", "cycle_rl_n"),
            ("rl20_n", "cycle_rl_20n"),
        ]:
            entry["current_" + f] = b[n]
        for f in b:
            if f.endswith(("_peak_n", "_mean20_n")):
                entry[f] = b[f]
        close(float(entry["total_deg"]), float(b["target_deg"]), "target")
        current.append(entry)
    stats = pair_stats(current)
    check(
        len(current) == 7176
        and stats["net_error"]["old_above_2"] == 6670
        and not stats["net_error"]["new_above_2"],
        "relative route comparison",
    )
    return stats, current


def pressure(fine):
    data, extra = bp.plan()
    ext = set(extra)
    out = []
    for k, r in sorted(data.items()):
        v = fine[tuple(map(str, k))]
        a, b, n, m = bp.project(k, r)
        close(
            [float(v[nm]) for nm in ("first_goal", "last_goal")],
            np.degrees([a, b]),
            "area",
        )
        check(v["failed"] == "0" and r["exceeds_rate"] == "1", "pressure split")
        d = dict(
            zip(RAW_KEY.split(), key(r, RAW_KEY), strict=True),
            supplement=int(k in ext),
            heading_target=float(v["target_deg"]),
            waypoint_error=float(v["first_error"]),
            heading_error=float(v["error"]),
            after_1500=float(v["short_error"]),
            original_relative=float(r["error"]),
            planned_relative=float(v["relative_error"]),
            original_time_s=(n + m) * bp.DT,
            planned_time_s=float(v["first_s"]) + float(v["active_s"]),
            gap_ms=k[4] * 20,
            prior_input=r["cmd_sha"],
            planned_input=v["request_sha"],
        )
        for name in (
            "peak_xy",
            "cycle_rl_n",
            "cycle_rl_20n",
            "cycle_all_n",
            "cycle_wz",
            "cycle_psi_dot",
        ):
            d["original_" + name] = float(r[name])
            d["planned_" + name] = float(v["max_xy" if name == "peak_xy" else name])
        out.append(d)
    summaries = {
        "all": bp.changes(out),
        "supplement": bp.changes([r for r in out if r["supplement"]]),
    }
    for shape in ("step", "smooth"):
        summaries[shape] = bp.changes([r for r in out if r["shape"] == shape])
    check(len(out) == 8431 and summaries["smooth"]["count"] == 135, "pressure pairing")
    return summaries, out


def review(new=True):
    counts = audit_grid()
    registry = {}
    groups = {}
    label = {}
    for tag in (*BASIC, *EXTRA):
        a, stats = get(BASE / "fine", tag)
        groups[tag] = dict(**stats, repeat=join(registry, a))
        for k in a:
            label.setdefault(k, tag)
    check(len(registry) == counts["extended"], "missing development data")
    probe, _ = get(BASE / "fine_probe", "focus")
    check(join(registry, probe) == len(probe), "focus cases missing")
    out = dict(
        groups=groups, grid=counts, development=detail(registry), conditions=checks()
    )
    out["original_relative"], old = waypoint_set()
    out["variants"], variant_table, original = variants(registry, old)
    out["paired"], pair_table = relative_pairs(old, original, registry)
    out["pressure"], loads = pressure(registry)
    if new:
        extra, _ = get(BASE / "fine_new", "new")
        check(join(registry, extra) == 0, "duplicate external trial")
        out["new"] = detail(extra)
        label.update({k: "new" for k in extra})
    out["unique"] = detail(registry)
    out["integration"] = {
        name: max(abs(float(r[name])) for r in registry.values())
        for name in ("sparse_onset", "fine_onset", "sparse_release", "fine_release")
    }
    out["frames"] = sum(int(r["frames"]) for r in registry.values())
    return out, dict(
        heading_pairs=pair_table,
        heading_episodes=[dict(scope=label[k], **r) for k, r in registry.items()],
        terminal_comparison=variant_table,
        bounded_comparison=loads,
    )


if __name__ == "__main__":
    x, t = review(sys.argv[1:] == ["new"])
    print(x["grid"], x["integration"], {name: len(a) for name, a in t.items()})
