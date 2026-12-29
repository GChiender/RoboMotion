"""Offline comparisons of completed queue experiments, retaining every negative result."""

from collections import Counter
import numpy as np
from review import BASE, check, rows
from guard_review import combine, detail, ident
from heading_repeat import verify_row
from one_step import measured
from last_hold import review as review_hold, keep
from last_state import verify
from core_v03.controller import DT


def partition(bank):
    used = {}
    overlaps = {g: combine(used, detail(values)) for g, values in bank.items()}
    return list(used.values()), overlaps


def tick_delta(original, updated):
    ref, dest = map(detail, (original, updated))
    check(set(ref) == set(dest), "unpaired shifts")
    differences = []
    for k, x in ref.items():
        y = dest[k]
        check(
            all(
                x[f] == y[f]
                for f in (
                    "prior_sha",
                    "first_error",
                    "gap_turn",
                    "target_deg",
                    "first_s",
                    "internal_goal",
                )
            ),
            "changed prefix",
        )
        ticks = (float(y["active_s"]) - float(x["active_s"])) / DT
        if abs(ticks) < 1e-9:
            check(
                x["final_mit"] == y["final_mit"]
                and x["packet_hash"] == y["packet_hash"],
                "unexpected control",
            )
        else:
            check(
                abs(ticks - 1) < 1e-9 and x["final_mit"] != y["final_mit"],
                "shift count or identical trajectory",
            )
            differences.append(
                [
                    abs(float(y[f])) - abs(float(x[f]))
                    for f in (
                        "short_error",
                        "error",
                        "late_error",
                        "cycle_rl_20n",
                        "max_xy",
                    )
                ]
            )
    result = dict(pairs=len(ref), held=len(differences))
    v = np.array(differences).reshape(-1, 5)
    for j, f in enumerate(("early", "four", "ten", "rl20", "xy")):
        col = v[:, j]
        result.update(
            {
                f + "_" + n: val
                for n, val in dict(
                    improved=int(sum(col < -1e-10)),
                    worse=int(sum(col > 1e-10)),
                    worst=max(col, default=0.0),
                    best=min(col, default=0.0),
                ).items()
            }
        )
    return result


def verify_samples(before, hold, after):
    sampled = rows(BASE / "last_state" / "samples.csv")
    verify(before, sampled)
    baseline, trial, new = map(detail, (before, hold, after))
    changed = set(review_hold(hold))
    check(set(trial) == set(baseline) <= set(new), "missing observations")
    evidence = []
    for j, r in enumerate(before):
        key = ident(r)
        x = sampled[530 * j + 30]
        check(ident(x) == key and x["tick"] == "0", "observation index")
        s = int(np.sign(float(x["r"]) * int(x["sign"])))
        args = (
            s,
            np.radians(-float(x["imu_error"])),
            float(x["omega"]),
            np.radians(float(x["hip_prior"])),
        )
        first, retained = keep(*args), measured(*args)
        check(
            first == (key in changed) and (not retained or first),
            "inconsistent hold logic",
        )
        expected = trial[key] if retained else r
        observed = new[key]
        for f in (
            "final_mit",
            "initial_mit",
            "request_sha",
            "packet_hash",
            "target_deg",
            "short_error",
            "error",
            "late_error",
            "active_s",
            "cycle_rl_n",
            "cycle_rl_20n",
        ):
            check(expected[f] == observed[f], ("different command outcome", key, f))
        evidence.append(
            dict(
                **{k: r[k] for k in "label sign mu r n g m".split()},
                first_layer=int(first),
                kept=int(retained),
                left_deg=s * np.degrees(args[1]),
                rebound_deg=-s * np.degrees(args[3]),
                travel_deg=s * np.degrees(args[2] * DT),
                original=r["late_error"],
                trial=trial[key]["late_error"],
                selected=observed["late_error"],
                improved=int(
                    abs(float(trial[key]["late_error"])) < abs(float(r["late_error"]))
                ),
            )
        )
    return evidence


def older():
    import stage_compare, guard_review, rebound, idle_imu, pair_rule, turning_back, audit_transients, pair_transients, queue_witness, queue_series
    from joint_guard import data
    from stand_batch import coverage
    from stage_compare import stage_summary

    print(
        "Reconstructing the original queue, hip, release and stand controls", flush=True
    )
    info = {
        "reference": stage_compare.verify_references(),
        "initial": guard_review.original(),
        "transients": len(audit_transients.read()),
        "local_dev": guard_review.verify(BASE / "local_dev", ["dev"], "local"),
        "local_short": guard_review.verify(BASE / "local_short", ["short"], "local"),
    }
    for name, func in (
        ("rebound", rebound.review),
        ("idle_fir", idle_imu.audit),
        ("pair_rule", pair_rule.verify),
        ("turning_back", turning_back.verify),
    ):
        a = rows(BASE / (name + ".csv"))
        func(a)
        info[name] = len(a)
    for tag, a in [
        ("local", pair_transients.verify(BASE / "local_traces", "local")),
        ("clock", queue_witness.compare(BASE / "clock_traces", BASE / "clock_focus")),
    ]:
        saved = rows(BASE / (tag + "_traces") / "summary.csv")
        for stored, b in zip(saved, a, strict=True):
            verify_row(stored, b)
        info[tag + "_raw"] = len(a)
    for name, tag in [("bound", "focus"), ("bound", "short")]:
        info[name + "_" + tag] = coverage(BASE / (name + "_" + tag), tag, name)
    card = []
    errors = []
    for name, stage in [
        ("local", "short"),
        ("local", "dev"),
        ("bound", "focus"),
        ("bound", "short"),
        ("harmonic", "focus"),
        ("clock", "focus"),
        ("clock", "short"),
    ]:
        folder = BASE / (name + "_" + stage)
        a = (
            queue_series.inspect_group(folder, stage, name)
            if name in ("harmonic", "clock")
            else data(folder)
        )
        x, b = stage_summary(name, stage, a)
        card.append(x)
        errors.extend(b)
    return info, card, errors


if __name__ == "__main__":
    result = older()
    print("checked", len(result[0]), len(result[1]), len(result[2]))
