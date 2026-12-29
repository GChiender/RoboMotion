"""Collect existing deterministic MuJoCo results. The program has no training interface."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from review import ROOT, BASE, rows, check
from queue_audit import verify_samples, partition, tick_delta, older
from queue_totals import summarize, quantized, checks
from guard_review import detail, ident
from experiment_audit import fading_criterion, compare_saved, singles, gates
import schedule_check, motion_catalog, queue_repeat, sustained_suite, release_bound
from stage_compare import stage_summary, comparison, make_rows, check_extra
from queue_plan import groups, extra_tests
from joint_guard import data
from delay_check import CONDITIONS
from audit import save, check_same
from queue_series import inspect_group
import fading as selected
import queue_suite, interior
import sample_clocks, clock_frames, time_weights
import preflight_card
import costs, pair_browser
import archived_edges, edge_model, edge_initial
import slew_review
import reset_bound, reset_contact
import mid_time_review, momentum_review, time_intervention
import adjacent_mid, queue_coverage

FINAL = BASE / "final"


def recheck():
    d = preflight_card.read_report()
    result = preflight_card.assess(d)
    return dict(allow_training=d["stage"]["allow_training"], **result)


def verify_clock():
    location = BASE / "sample_clocks"
    a, b, c = sample_clocks.check_archive()
    frames = clock_frames.records()
    for f, items in dict(integral=a, alignment=b, spans=c, **frames).items():
        compare_saved(location / (f + ".csv"), items)
    sources = {r["name"]: r for r in a if r["tail_ms"] == "0"}
    joins = [r for r in b if r["name"] in ("D04", "D05") and r["stream"] == "imu"]
    return dict(
        camera_frames=len(frames["camera_prior"]),
        nearest_later=sum(r["imu_nearest_future"] for r in frames["camera_prior"]),
        board_mit=sum(r["target_count"] for r in joins),
        older_by_host=sum(r["changed"] for r in joins),
        shifts={k: v["host_final_deg"] for k, v in sources.items()},
    )


def phases(bank):
    check("new" in bank and "extra" in bank, "missing independent grid")
    development = {g: a for g, a in bank.items() if g not in ("new", "extra")}
    a, _ = partition(development)
    b, c = bank["new"], bank["extra"]
    check_extra(a, b)
    check_extra(a + b, c)
    return {"development": a, "new": b, "extra": c, "all": a + b + c}


def rollup(bank):
    unique, _ = partition(bank)
    p = [dict(dimension="union", **summarize("all", unique))]
    parts = defaultdict(list)
    for r in unique:
        queue, (s, mu, w, n, g, m) = ident(r)
        for k, v in (
            ("queue", queue),
            ("relation", "same" if s == 1 else "reverse"),
            ("first", "left" if w > 0 else "right"),
            ("gap_ms", str(g * 20)),
            ("mu", str(mu)),
        ):
            parts[k, v].append(r)
    for (k, v), a in sorted(parts.items()):
        p.append(dict(dimension=k, **summarize(v, a)))
    return p


def chronology(bank, order):
    check(set(bank) == set(order) and len(order) == len(bank), "unexpected group set")
    cards = []
    issues = []
    for key in order:
        a = bank[key]
        version, tag = key.split("/")
        x, b = stage_summary(version, tag, a)
        cards.append(x)
        issues.extend(b)
    return cards, issues


def earlier():
    info, sc, errs = older()
    baseline = make_rows()
    original_rows = {"original/" + k: a for k, a in baseline.items()}
    history, problems = chronology(original_rows, list(original_rows))
    q = {g: quantized(g) for g in ("focus", "short", "mirror")}
    a, b = chronology(
        {"quantum/" + k: v for k, v in q.items()}, ["quantum/" + k for k in q]
    )
    q_union, overlap = partition(q)
    info["first_release"] = summarize("quantum", q_union, True)
    info["first_repeats"] = overlap
    clocks = inspect_group(BASE / "clock_short", "short", "clock")
    info["additional_tick"] = tick_delta(clocks, q["short"])
    samples = verify_samples(
        rows(BASE / "last_state/episodes.csv"), rows(BASE / "last_hold.csv"), q["focus"]
    )
    trial = rows(BASE / "interior.csv")
    compare_saved(BASE / "interior-summary.csv", interior.verify(trial))
    info["interior_cases"] = len(trial)
    check(len({tuple(sorted(r.keys())) for r in history + sc + a}) == 1, "stage keys")
    return info, history + sc + a, problems + errs + b, samples, baseline, q


def extreme_witnesses(tag, a):
    result = []
    for field in (
        "first_error",
        "short_error",
        "error",
        "late_error",
        "late_drift",
        "relative_error",
        "cycle_wz",
        "cycle_psi_dot",
        "late_wz",
        "late_heading",
        "final_peak",
        "cycle_rl_20n",
        "cycle_rl_n",
        "cycle_all_n",
        "late_load",
        "max_xy",
        "late_last_ms",
        "tail_xy_max",
    ):
        r = max(a, key=lambda x: abs(float(x[field])))
        result.append(
            dict(
                group=tag,
                metric=field,
                signed_value=r[field],
                **{
                    f: r[f]
                    for f in "label sign mu r n g m target_deg short_error error late_error cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n max_xy held_tick proposed_tick interior_steps extended_failed final_mit".split()
                },
            )
        )
    return result


def evidence(name):
    path = BASE / (name + "_traces")
    with selected.activate():
        raw = queue_suite.witness_check(name)
        compare_saved(path / "summary.csv", raw)
        sites = queue_suite.layout_check(name)
    _, dt = time_weights.collect()
    recordings = time_weights.replay(path, extra_tests(), CONDITIONS, dt)
    clock = time_weights.summarize(recordings)
    return raw, sites, recordings, clock


def extras():
    single, trials = singles()
    schedule, index = schedule_check.inspect()
    return dict(single=single, schedule=schedule), {**trials, **index}


def prototypes(bank, order=("focus", "stress", "short", "mirror")):
    check(
        len(set(order)) == len(order) and "stress" in order and set(order) <= set(bank),
        "missing comparison group",
    )
    rows_by_stage = {}
    transaction = []
    for stage in order:
        initial = sustained_suite.read(stage)
        wide = release_bound.read(stage)
        rows_by_stage["sustained/" + stage] = initial
        rows_by_stage["reserve/" + stage] = wide
        values = gates(initial, wide, bank[stage])
        for field, version in (
            ("reserve", release_bound.NAME),
            ("selected", selected.NAME),
        ):
            transaction.append(dict(stage=stage, version=version, **values[field]))
    if "dev" in bank:
        rows_by_stage["reserve/dev"] = release_bound.read("dev")
    stages, failed = chronology(rows_by_stage, list(rows_by_stage))
    notes = {
        "weakened": fading_criterion(rows(BASE / "observed_stress.csv"), bank["stress"])
    }
    return notes, stages, failed, transaction


def examples(references):
    p = pair_browser.payload(references)
    out = []
    for k, q in p.items():
        r = references[(q["delay"], pair_browser.EXAMPLES[k])]
        for name in ("prior", "current"):
            y = q[name]
            out.append(
                dict(
                    example=k,
                    control=q["previous"] if name == "prior" else "--planned",
                    prefix=q["prefix"],
                    **{f: r[f] for f in "label sign mu r n g m".split()},
                    second_s=(y["zero"] - y["start"]) * 0.02,
                    **{
                        f: y[f]
                        for f in "ok short four late vmax hmax maxload maxbox maxxy wheel_hits unsettled".split()
                    },
                )
            )
    check(len(out) == 22, "example pairs")
    return out


def development():
    bank = {k: selected.read(k) for k in groups if k not in ("new", "extra")}
    proof, cards, bad, shifts = prototypes(bank)
    unique, repeats = partition(bank)
    check(len(unique) == 16126, "incomplete development coverage")
    summary = summarize("development", unique, True)
    catalogue = motion_catalog.build(bank)
    examples(detail(unique))
    check(
        len(catalogue) == len(unique)
        and sum(r["fail"] for r in catalogue) == summary["fails"],
        "index mismatch",
    )
    raw, sites, _, _ = evidence(selected.NAME)
    check(
        len(raw) == 64 and sites["layouts"] == 34 and sites["count"] == 272,
        "incomplete scenario evidence",
    )
    return dict(
        candidate=selected.NAME,
        summary=summary,
        repeats=repeats,
        sites=sites,
        traces=len(raw),
        training=False,
        unresolved=summary["fails"] + sites["failures"],
        **proof,
    )


def assemble():
    name = selected.NAME
    info, history, issues, samples, baseline, q = earlier()
    summary = dict(
        status=recheck(), candidate=name, previous=info, measured=verify_clock()
    )
    summary["projection"] = slew_review.review()
    summary["terminal_probe"] = reset_bound.review()
    summary["terminal_contact"] = reset_contact.review()
    summary["mid_timing"] = mid_time_review.review()
    summary["mid_history"] = adjacent_mid.review()
    summary["yaw_momentum"] = momentum_review.review()
    summary["timing_cross"] = time_intervention.review()
    summary["edges"] = dict(
        archive=archived_edges.verify(),
        model=edge_model.review(),
        sensitivity=edge_initial.review(),
    )
    extra, tables = extras()
    summary.update(extra)
    tables.update(sample_decisions=samples)
    bank = {}
    for tag in groups:
        print("Reading", tag, flush=True)
        bank[tag] = selected.read(tag)
    index = {name + "/" + k: v for k, v in bank.items()}
    card, bad = chronology(index, list(index))
    proof, more, other, transaction = prototypes(bank)
    info.update(proof)
    tables.update(
        stages=history + more + card,
        violations=issues + other + bad,
        proposed_changes=transaction,
    )
    totals = []
    for tag, a in bank.items():
        totals.append(summarize(tag, a, True))
    u, repeats = partition(bank)
    plan = phases(bank)
    check(
        len(plan["all"]) == len(u) == 26366 and len(plan["development"]) == 16126,
        "motion count",
    )
    summary.update(repeated=repeats, original_rows=sum(map(len, bank.values())))
    summary["acceptance"] = {k: summarize(k, a) for k, a in plan.items()}
    tables.update(
        coverage=totals,
        catalog=motion_catalog.build(bank),
        breakdown=rollup(bank),
        extremes=[r for k, a in plan.items() for r in extreme_witnesses(k, a)],
    )
    comparisons = []
    for source, groupset in [("original", baseline), ("quantum", q)]:
        for tag, a in groupset.items():
            comparisons.append(dict(source=source, **comparison(tag, a, bank[tag])))
    previous = {
        g: sustained_suite.read(g) for g in ("focus", "stress", "short", "mirror")
    }
    pressure, cost = costs.report(tables["catalog"], u, baseline, previous)
    summary["same_area"] = pressure
    tables.update(paired=comparisons, examples=examples(detail(u)), **cost)
    check(
        len(tables["catalog"]) == len(u)
        and sum(r["fail"] for r in tables["catalog"])
        == summary["acceptance"]["all"]["fails"],
        "index mismatch",
    )
    paired, rejected, motions = queue_coverage.analyze(tables["catalog"])
    summary["crossed"] = paired
    tables["crossed_motions"] = motions
    if rejected:
        tables["crossed_rejections"] = rejected
    summary["repeated_extremes"] = queue_repeat.review(bank)
    raw, sites, recordings, clock = evidence(name)
    summary.update(traces=len(raw), layouts=sites, clock_replay=clock)
    tables.update(gyro_times=recordings, timing=clock)
    return summary, tables


def main():
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    sub = p.add_mutually_exclusive_group(required=True)
    sub.add_argument("--check", action="store_true")
    sub.add_argument("--write", action="store_true")
    sub.add_argument("--earlier", action="store_true")
    sub.add_argument("--development", action="store_true")
    a = p.parse_args()
    if a.development:
        from audit import norm

        result = development()
        print(json.dumps(norm(result)))
        if result["unresolved"]:
            raise SystemExit(1)
        return
    if a.earlier:
        _, history, issues, samples, _, _ = earlier()
        with TemporaryDirectory() as path:
            save(
                Path(path) / "temp",
                verify_clock(),
                dict(stages=history, violations=issues, samples=samples),
            )
        print("Verified earlier stages", len(history), len(issues))
        return
    if a.write:
        check(not FINAL.exists(), "existing results")
    report, files = assemble()
    if a.write:
        save(FINAL, report, files)
    else:
        with TemporaryDirectory() as path:
            out = Path(path) / "temp"
            save(out, report, files)
            check_same(FINAL, out)
    print(
        json.dumps(
            dict(
                candidate=report["candidate"],
                verified=True,
                failures=report["acceptance"]["all"]["fails"],
                traces=report["traces"],
                layouts=report["layouts"],
                training=report["status"]["allow_training"],
            )
        )
    )


if __name__ == "__main__":
    main()
