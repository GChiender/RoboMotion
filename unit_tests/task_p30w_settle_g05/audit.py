"""Rebuild the local simulation report. No route to a training process or a robot."""

import argparse
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from measure import tl
import review as review
from review import ROOT, BASE, check, rows
import pressure_review
import contrast_report
import score_review
import causal
import final_pressure_review
import drift_axes
import drift_parts
import contact_project
import fine_review
import stand_review
import spring_limit
import closed_review
import archived_imu
import sustained_replay
import mit_review
import brake_blocks


def norm(s):
    return json.loads(
        json.dumps(s, ensure_ascii=False, allow_nan=False, default=lambda x: x.item())
    )


def require_diagnostic(stage):
    check(stage["stage"] == "offline_simulation_and_preflight_only", "wrong phase")
    check(
        all(
            stage[k] is False
            for k in ("allow_training", "holdout_read", "deployable", "hardware_io")
        ),
        "wrong scope",
    )
    check(stage["ppo_samples"] == stage["updates"] == 0, "nonzero training")
    trial = stage["fixtures"]
    check(
        trial["samples"] == trial["updates"] == 0
        and trial["optimizer_created"] is False
        and trial["checkpoint_loaded"] is False,
        "unexpected optimizer",
    )
    check(
        stage["independent_real"]
        == dict(
            accepted_sessions=0,
            required_sessions=2,
            minimum_sequences_each=5,
            calibrated_external_pose=False,
        ),
        "expected no new sessions",
    )
    check(
        set(stage["missing"])
        == {
            "independent_boot_calibration",
            "locked_second_boot",
            "calibrated_side_and_top_view",
            "independent_contact_evidence",
            "group_specific_release",
        },
        "missing independent data requirements",
    )


def check_stream(counts):
    check(
        counts
        == dict(
            episodes=600,
            different_stream_digests=300,
            signed_zeros=198900,
            ticks=355920,
            observed=10800,
            skipped=8640,
            prior_controlled=0,
            tail=45000,
            attempts=345600,
            slew=172800,
            limited=0,
        ),
        "causal mismatch",
    )
    check(
        counts == json.loads((BASE / "causal/stream.json").read_text()),
        "input summary mismatch",
    )


def secondary():
    stream = causal.audit(BASE / "causal")
    check_stream(stream)
    diagnostics = contact_project.audit(BASE / "projected.csv")
    x = drift_axes.audit(BASE / "directions")
    y = drift_parts.verify(BASE / "parts")
    check(
        rows(BASE / "parts/means.csv")
        == [{k: str(v) for k, v in r.items()} for r in y],
        "geometry averages",
    )
    return dict(stream=stream, extensions=diagnostics), dict(
        drift_directions=x, drift_geometry=y
    )


def brief_spin(spin):
    groups = {k: r for k, r in spin.items() if isinstance(r, dict) and "count" in r}
    fields = list(dict.fromkeys(k for r in groups.values() for k in r))
    return [
        dict(
            group=name,
            **{
                k: (
                    "|".join(map(str, r[k]))
                    if k == "worst_end_id" and k in r
                    else r.get(k)
                )
                for k in fields
            },
        )
        for name, r in groups.items()
    ]


def load_table(report):
    out = []
    for shape, summary in report["matched"].items():
        for k, contrast in summary["changes"].items():
            a = summary["before"]
            b = summary["after"]
            out.append(
                dict(
                    shape=shape,
                    measure=k,
                    count=a["count"],
                    prior_max=a["max_abs"][k],
                    current_max=b["max_abs"][k],
                    prior_mean=a["mean_abs"][k],
                    current_mean=b["mean_abs"][k],
                    **contrast,
                )
            )
    return out


def coverage(scores, directions, cross):
    out = []
    for k in ("nominal", "one_ms", "all"):
        axes = directions["per_scope"][k]
        data = scores["common_sign"] if k == "nominal" else cross["results"][k]
        records = [
            dict(
                metric="angle",
                actions=axes["positive"] + axes["negative"],
                profiles=axes["profiles"],
                floor_001=axes["gain_over_001"],
                floor_005=axes["gain_over_005"],
                floor_01=axes["gain_over_01"],
            )
        ]
        if k == "nominal":
            check(
                {n: v for n, v in records[0].items() if n != "metric"} == data["angle"],
                "independent nominal counts",
            )
        records.extend(dict(metric=m, **data[m]) for m in ("joint", "strict"))
        for n in ("profiles", "actions", "floor_001", "floor_005", "floor_01"):
            check(
                records[0][n] >= records[1][n] >= records[2][n] >= 0,
                "nested motion criteria",
            )
        out.extend(dict(scope=k, **r) for r in records)
    return out


def stage_table(stats):
    return [
        dict(mu=mu, measure=k, count=r["episodes"], **s)
        for mu, r in stats["groups"].items()
        for k, s in r["absolute"].items()
    ]


def preparation():
    stage = json.loads((BASE / "preflight/review.json").read_text())
    require_diagnostic(stage)
    print("Verifying angle traces and preflight", flush=True)
    spin = review.report_spin()
    check(
        spin["unique_reverse"]["count"] == 4110
        and spin["unique_same"]["count"] == 1667,
        "bounded coverage",
    )
    result = dict(
        stage=stage,
        spin=spin,
        replay=review.repeat_stats(),
        interventions=review.probe_report(),
        preflight=review.report_preflight(),
    )
    print("Verifying stage contrasts and signed perturbations", flush=True)
    delays = review.delay_stats()
    check(
        len(delays) == 8
        and all(
            d["mid"]["all"]["complete"] == 600
            and d["mid"]["all"]["flags"] == 0
            and d["spin"]["complete"] == 18
            and d["spin"]["flags"] == 0
            for d in delays.values()
        ),
        "delay failures",
    )
    phase = contrast_report.transitions()
    check(phase["cases"] == 4800 and not phase["flags"], "segmented delays")
    directions, detail = contrast_report.directions()
    scores, common = score_review.verify()
    cross, extras = score_review.inspect_cross(common)
    check(cross["contrasts"] == 7137 and cross["references"] == 1380, "missing replay")
    result.update(
        delays=delays,
        stages=phase,
        directions=directions,
        objective=scores,
        intersection=cross,
    )
    tables = dict(
        angle_summary=brief_spin(spin),
        delay_summary=contrast_report.delay_table(delays),
        directions=detail,
        stage_contrasts=stage_table(phase),
        objective_common=common,
        objective_cross=extras,
        coverage=coverage(scores, directions, cross),
    )
    print("Verifying same-direction stress data and all four wheel loads", flush=True)
    result.update(
        initial_raw=review.pressure_report(),
        firm=review.pressure_report(BASE / "firm"),
        impact=review.impact_report(),
        initial_distinct=review.distinct_report(),
        raw=review.pressure_report(BASE / "sensed", "Sensed"),
    )
    full, matrix = pressure_review.checks()
    result["bilateral"] = full
    check(full["unique"]["over_rate"] > 0, "unrestricted traces must not be promoted")
    check(
        len(matrix) == 3936 and sum(d["sensed"] != "ok" for d in matrix) == 4,
        "preserve interrupted input rows",
    )
    tables.update(earlier_load=load_table(result["raw"]), pressure_matrix=matrix)
    aux, diag = secondary()
    result.update(aux)
    tables.update(diag)
    print("Reconciling all matched and independent pressure tests", flush=True)
    rule, records, forces = final_pressure_review.checks()
    check(len(records) == 8431 and rule["above_1_3"] > 0, "raw data missing")
    result["centered"] = rule
    tables.update(
        matched_load=load_table(rule), pressure_episodes=records, wheel_loads=forces
    )
    result["spring"] = spring_limit.audit(BASE / "spring.csv")
    print(
        "Checking nominal, delayed and additional single turns against their own IMU packets",
        flush=True,
    )
    result["from_stand"], extra = stand_review.assess()
    check(
        result["from_stand"]["new_count"] == 444
        and result["from_stand"]["old_failure"] == 22
        and result["from_stand"]["new_failure"] == 0,
        "single-turn envelope",
    )
    tables.update(extra)
    result["archived_imu"] = archived_imu.audit()
    check(
        result["archived_imu"]["groups"] == 10
        and result["archived_imu"]["intervals"] == 60,
        "archived intervals",
    )
    result["fixed"], tables["sustained"] = sustained_replay.audit()
    print(
        "Checking native archived MIT timing, endpoints and 16-axis diagnostics",
        flush=True,
    )
    result["native"], extra = mit_review.audit()
    check(
        result["native"]["historical"] == 30
        and result["native"]["total"] == 960
        and result["native"]
        == json.loads((BASE / "mit_stats/decision.json").read_text()),
        "native evidence",
    )
    tables.update(extra)
    result["blocks"], extra = brake_blocks.audit()
    check(
        result["blocks"]["combinations"] == 1920
        and result["blocks"]["terms"] == 600
        and result["blocks"]
        == json.loads((BASE / "block_stats/decision.json").read_text()),
        "braking state decomposition",
    )
    tables.update(extra)
    print(
        "Reconstructing wheel commands and paired costs across all conditions",
        flush=True,
    )
    result["wheel_feedback"], extra = closed_review.audit()
    feedback = result["wheel_feedback"]
    check(
        (
            feedback["total"],
            feedback["conditions"],
            feedback["replayed"],
            len(extra["feedback_pairs"]),
        )
        == (14400, 8, 1200, 9600),
        "feedback coverage",
    )
    tables.update(extra)
    return result, tables


def settle():
    result, tables = preparation()
    print(
        "Reconciling whole-route heading, braking, delayed and layout measurements",
        flush=True,
    )
    total, paired = fine_review.review(new=True)
    check(
        total["new"]["count"] == 640
        and total["pressure"]["all"]["count"] == 8431
        and total["unique"]["count"] == total["grid"]["extended"] + 640,
        "whole route scope",
    )
    result["heading"] = total
    tables.update(paired)
    return result, tables


def save(dest, summary, tables):
    values = norm(summary)
    clean = norm(tables)
    dest.mkdir(exist_ok=False, parents=True)
    tl.dump(dest / "decision.json", values)
    for k, v in clean.items():
        check(
            v and all(r.keys() == v[0].keys() for r in v), "inconsistent columns " + k
        )
        tl.table(dest / (k + ".csv"), v)


def check_same(here, other):
    names = {f.name for f in here.iterdir()}
    check(
        names == {f.name for f in other.iterdir()} and "decision.json" in names,
        "unequal output sets",
    )
    for n in names:
        if n.endswith(".json"):
            check(
                json.loads((here / n).read_text())
                == json.loads((other / n).read_text()),
                n,
            )
        else:
            check((here / n).read_bytes() == (other / n).read_bytes(), n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", type=Path)
    opts = parser.parse_args()
    if opts.write and (ROOT / opts.write).exists():
        parser.error("select a new output directory")
    result, tables = settle()
    if opts.check:
        with TemporaryDirectory() as tmp:
            test = Path(tmp) / "new"
            save(test, result, tables)
            check_same(BASE / "results", test)
    else:
        save(ROOT / opts.write, result, tables)
    print(
        json.dumps(
            dict(
                verified=True,
                tables={n: len(a) for n, a in tables.items()},
                allow_training=result["stage"]["allow_training"],
                ppo_samples=result["stage"]["ppo_samples"],
                updates=result["stage"]["updates"],
                raw_above_limit=result["centered"]["unique"]["over_rate"],
            )
        )
    )
