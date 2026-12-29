"""Report benefits and costs on matching first-leg histories. No controller selection."""

from collections import defaultdict
from math import isfinite
from statistics import mean
from guard_review import ident, detail
from review import BASE, rows, close, check
import bounded_pairs as bp

TOL = 1e-7


def delta(a, b):
    x = abs(float(b)) - abs(float(a))
    check(isfinite(x), "nonfinite comparison")
    return x


def paired_terms(source, a, b, code):
    check(
        ident(a) == ident(b)
        and all(
            a[k] == b[k]
            for k in (
                "prior_sha",
                "first_goal",
                "last_goal",
                "target_deg",
                "gap_turn",
                "first_s",
                "first_error",
            )
        ),
        "unmatched history",
    )
    old = bool(int(a["failed"]))
    current = bool(int(b["failed"]))
    long = "late_error" in a
    legacy = int(a["extended_failed"]) if long else None
    new = int(b["extended_failed"])
    dist = delta(a["max_xy"], b["max_xy"])
    rl = delta(a["cycle_rl_20n"], b["cycle_rl_20n"])
    allforce = delta(a["cycle_all_n"], b["cycle_all_n"])
    change = delta(a["error"], b["error"])
    p = delta(a["late_error"], b["late_error"]) if long else None
    better = change < -TOL
    travel = dist > TOL
    load = allforce > TOL
    return dict(
        source=source,
        case=code,
        queue=b["label"],
        change_s=delta(a["active_s"], b["active_s"]),
        delta_abs4=change,
        delta_abs10=p if long else "",
        delta_xy_m=dist,
        delta_lr20_n=rl,
        delta_any_wheel_n=allforce,
        original_4_deg=float(a["error"]),
        current_4_deg=float(b["error"]),
        original_xy_m=float(a["max_xy"]),
        current_xy_m=float(b["max_xy"]),
        changed=int(a["mit_hash"] != b["mit_hash"]),
        resolved=int(legacy and not new) if long else int(old and not current),
        introduced=int(new and not legacy) if long else int(current and not old),
        angle_gain=int(better),
        angle_cost=int(change > TOL),
        distance_gain=int(dist < -TOL),
        distance_cost=int(travel),
        load_gain=int(allforce < -TOL),
        load_cost=int(load),
        rear_gain=int(rl < -TOL),
        rear_cost=int(rl > TOL),
        angle_with_distance_cost=int(better and travel),
        angle_with_load_cost=int(better and load),
        angle_with_no_increase=int(better and not travel and not load and rl <= TOL),
    )


def metrics(name, d):
    def field(f):
        return [r[f] for r in d]

    check(len(d) > 0 and len({r["case"] for r in d}) == len(d), "duplicated scenario")
    out = dict(group=name, n=len(d))
    for f in (
        "changed",
        "resolved",
        "introduced",
        "angle_gain",
        "angle_cost",
        "distance_gain",
        "distance_cost",
        "load_gain",
        "load_cost",
        "rear_gain",
        "rear_cost",
        "angle_with_distance_cost",
        "angle_with_load_cost",
        "angle_with_no_increase",
    ):
        out[f] = sum(field(f))
    for f in (
        "change_s",
        "delta_abs4",
        "delta_xy_m",
        "delta_lr20_n",
        "delta_any_wheel_n",
    ):
        seq = field(f)
        out[f + "_mean"] = mean(seq)
        out[f + "_max"] = max(seq)
        out[f + "_min"] = min(seq)
        out[f + "_case"] = d[seq.index(max(seq))]["case"]
    return out


def bind_unbounded(original, lookup):
    check(len(original) == 8431, "raw population")
    out = []
    seen = set()
    for r in original:
        k = bp.shape_key(r)
        check(k not in seen and ("nominal", k) in lookup, "pressure pairing")
        seen.add(k)
        q = lookup["nominal", k]
        close(float(r["heading_target"]), float(q["target_deg"]), "different target")
        check(int(r["gap_ms"]) == 20 * k[4] and r["shape"] in ("step", "smooth"), "gap")
        m = {
            f: (v if f in ("shape", "prior_input", "planned_input") else float(v))
            for f, v in r.items()
        }
        m.update(
            planned_input=q["request_sha"],
            waypoint_error=float(q["first_error"]),
            heading_error=float(q["error"]),
            after_1500=float(q["short_error"]),
            planned_relative=float(q["relative_error"]),
            planned_time_s=float(q["first_s"]) + float(q["active_s"]),
        )
        for f in (
            "peak_xy",
            "cycle_rl_n",
            "cycle_rl_20n",
            "cycle_all_n",
            "cycle_wz",
            "cycle_psi_dot",
        ):
            m["planned_" + f] = float(q["max_xy" if f == "peak_xy" else f])
        out.append(m)
    return out


def pressure(items):
    bound = bp.changes(items)
    check(bound["count"] == 8431, "incomplete pairing")
    return dict(
        all=bound,
        **{
            shape: bp.changes([r for r in items if r["shape"] == shape])
            for shape in ("step", "smooth")
        },
    )


def report(catalog, current, original, previous):
    lookup = detail(current)
    code = {ident(r): r["case"] for r in catalog}
    check(
        len(code) == len(catalog) == len(lookup) and code.keys() == lookup.keys(),
        "unknown cases",
    )
    unbounded = bind_unbounded(rows(BASE / "results/bounded_comparison.csv"), lookup)
    for r in unbounded:
        r["case"] = code["nominal", bp.shape_key(r)]
    out = []
    all_pairs = []
    for source, records in (("original", original), ("sustained", previous)):
        summary = []
        for name, a in records.items():
            stats = [
                paired_terms(source, r, lookup[k], code[k])
                for k, r in detail(a).items()
            ]
            out.append(metrics(source + "/" + name, stats))
            if source == "original" and name in ("dev", "new"):
                summary.extend([t for t in stats if t["queue"] == "nominal"])
            all_pairs.extend([dict(stage=name, **q) for q in stats])
        if summary:
            check(len(summary) == 10719, "nominal history")
            out.append(metrics("original/nominal", summary))
    return pressure(unbounded), dict(
        cost_by_case=all_pairs, cost_summary=out, raw_vs_current=unbounded
    )
