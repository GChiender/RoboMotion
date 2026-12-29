"""Pair equal commanded routes, keep the 4s window distinct from the 10s follow-up."""

from collections import Counter
import json
import numpy as np
from guard_review import ident, detail, cases, summarize, base
from stand_batch import stats
from stand_guard import problems
from review import BASE, check, finite, rows
from heading_drivers import inputs, assess, reasons, named
from heading_repeat import verify_row

COMPARISONS = "short_error error cycle_rl_n cycle_rl_20n cycle_all_n max_xy cycle_wz cycle_psi_dot final_peak".split()
LATE = "extended_failed extended_affected late_above_one late_mean_abs late_p95 late_error late_drift window_v window_omega late_v late_omega late_last_ms late_wz late_heading tail_travel tail_peak_rl tail_load tail_xy_max".split()


def check_extra(previous, current):
    check(
        {named(r) for r in current}.isdisjoint({named(r) for r in previous}),
        "reused motion, independent of timing",
    )
    return True


def verify_references():
    saved = BASE / "queue_margin"
    report, queues, failed = assess(BASE / "heading_drivers")
    check(
        report == json.loads((saved / "status.json").read_text()), "queue diagnostics"
    )
    for a, name in ((queues, "queues"), (failed, "failed")):
        for original, row in zip(rows(saved / (name + ".csv")), a, strict=True):
            verify_row(original, row)
    return report


def make_rows():
    old = {"dev": base()["dev"]}
    old["short"] = [
        r
        for f in sorted((BASE / "short_extension").glob("batch*.csv"))
        for r in rows(f)
    ]
    for tag, bank in inputs().items():
        prior = [
            dict(label="nominal", **r, hit="", clearance_m="") for r in bank.values()
        ]
        for f in sorted((BASE / "heading_drivers").glob(tag + "_*.csv")):
            prior += rows(f)
        old["new" if tag == "new" else "stress"] = prior
    for stage, a in old.items():
        check(set(detail(a)) == set(cases([stage])), "incomplete reference group")
    return old


def comparison(stage, prior, candidate):
    a, b = map(detail, (prior, candidate))
    check(set(a) == set(b), "unpaired examples")
    kset = sorted(a)
    count = len(kset)
    same = lambda f: sum(a[k][f] == b[k][f] for k in kset)
    for field in (
        "first_goal",
        "last_goal",
        "target_deg",
        "first_error",
        "gap_turn",
        "prior_sha",
    ):
        check(same(field) == count, ("incompatible prefix", field))
    result = dict(
        stage=stage,
        count=count,
        prefix_equal=same("prior_sha"),
        request_equal=same("request_sha"),
        packet_equal=same("packet_hash"),
        mit_equal=same("mit_hash"),
    )
    for field in COMPARISONS:
        l, r = (np.array([abs(float(bank[k][field])) for k in kset]) for bank in (a, b))
        diff = r - l
        check(np.isfinite(diff).all(), "paired difference")
        result.update(
            {
                field + "_" + key: val
                for key, val in dict(
                    before=l.mean(),
                    after=r.mean(),
                    before_max=l.max(),
                    after_max=r.max(),
                    improved=(diff < -1e-10).sum(),
                    regressed=(diff > 1e-10).sum(),
                    largest_increase=diff.max(),
                    largest_decrease=diff.min(),
                ).items()
            }
        )
    before = np.array([int(a[k]["failed"]) for k in kset])
    after = np.array([int(b[k]["failed"]) for k in kset])
    return dict(
        **result,
        failed_before=before.sum(),
        failed_after=after.sum(),
        new_failures=((before == 0) & (after == 1)).sum(),
        rescued=((before == 1) & (after == 0)).sum(),
    )


def stage_summary(version, stage, a):
    wide = "extended_failed" in a[0]
    check(all(("extended_failed" in r) == wide for r in a), "mixed dwell windows")
    s = stats(a, False) if wide else summarize(a, False)
    prefix = dict(version=version, stage=stage)
    meta = {
        k: v
        for k, v in s.items()
        if not k.startswith("extended") and k not in LATE and k != "failure_types"
    }
    card = dict(**prefix, **meta, **{f: s.get(f, "") for f in LATE})
    bad = []
    for r in a:
        if not int(r["extended_failed" if wide else "failed"]):
            continue
        issues = problems(r) if wide else reasons(r)
        bad.append(
            dict(
                **prefix,
                violations=" ".join(issues),
                **{
                    f: r.get(f, "")
                    for f in "label sign mu r n g m status first_error short_error error late_error short_quiet quiet500 late_still cycle_wz cycle_psi_dot cycle_over_ms cycle_psi_ms clips wheel pre final_peak late_last_ms request_sha mit_hash".split()
                },
            )
        )
    check(len(bad) == s.get("extended_failed", s["failed"]), "missing violation")
    return card, bad
