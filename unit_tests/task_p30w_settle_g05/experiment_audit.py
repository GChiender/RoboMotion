"""Independent joins for the release ablation and for the single-turn policy."""

from math import degrees
from statistics import mean
from guard_review import detail, ident
from queue_audit import tick_delta
from heading_repeat import verify_row
from review import BASE, check, rows
import angle_pairs, fine_heading, short_forecast
import forecast_trace
from core_v03.controller import DT, LOW


def compare_saved(filename, a):
    expected = rows(filename)
    check(len(a) == len(expected) > 0, filename.name)
    for x, y in zip(expected, a, strict=True):
        verify_row(x, y)


def fading_criterion(a, results):
    check(len(a) == len(detail(a)), "repeated intervention")
    forecast_trace.compare("stress", a)
    identified = set()
    for r in a:
        prev = float(r["older_deg"])
        h = float(r["recent_deg"])
        change = float(r["decline_deg"])
        v = float(r["rate"])
        check(
            abs(prev - h - change) < 1e-10
            and v >= LOW
            and h > 0
            and float(r["left_deg"]) > degrees(v * DT * 2.5),
            "inconsistent prior observations",
        )
        if change >= degrees(DT * LOW):
            identified.add(ident(r))
    actual = {ident(r) for r in results if int(r["area_veto"])}
    check(identified == actual, "different release decisions")
    return dict(reserve=len(a), selected=len(actual), threshold=degrees(DT * LOW))


def gates(a, b, c):
    out = dict(reserve=tick_delta(a, b), selected=tick_delta(a, c))
    old, wide, current = map(detail, (a, b, c))
    for k, r in current.items():
        new = int(r["area_veto"])
        broad = int(wide[k]["area_veto"])
        check(
            0 <= new <= broad <= 1
            and new == int(r["final_mit"] != old[k]["final_mit"])
            and broad == int(wide[k]["final_mit"] != old[k]["final_mit"]),
            "extra operation",
        )
        # Re-run must match one of the two counterfactuals, including every sensor and scoring field.
        ref = wide[k] if new else old[k]
        verify_row(ref, {f: (ref["version"] if f == "version" else r[f]) for f in ref})
    return out


def single_summary(name, a):
    get = lambda prefix: [float(r[prefix + "worst"]) for r in a]
    x, y = get("orig_"), get("")
    return dict(
        group=name,
        n=len(a),
        held=sum(int(r["held"]) for r in a),
        improved=sum(l > r + 1e-10 for l, r in zip(x, y, strict=True)),
        regressed=sum(l + 1e-10 < r for l, r in zip(x, y, strict=True)),
        old_mean=mean(x),
        new_mean=mean(y),
        old_max=max(x),
        new_max=max(y),
        **{
            p + f: sum(int(r[p + f]) for r in a)
            for p in ("orig_", "")
            for f in ("within_one", "within_two")
        },
    )


def singles():
    transfer = rows(BASE / "stand_transfer.csv")
    baseline = fine_heading.explain(transfer)
    go = lambda r: (r["label"], float(r["mu"]), int(r["target"]))
    mapped = [
        dict(
            orig_worst=fine_heading.score(baseline[go(r)])["worst"],
            orig_within_one=fine_heading.score(baseline[go(r)])["within_one"],
            orig_within_two=fine_heading.score(baseline[go(r)])["within_two"],
            held=r["held"],
            **fine_heading.score(r),
        )
        for r in transfer
    ]
    local = [single_summary("transfer", mapped)]
    keys = set()
    for stage in ("60", "others"):
        a = rows(BASE / ("small_" + stage + ".csv"))
        paired = short_forecast.audit(stage, a)
        compare_saved(BASE / ("small_" + stage + "_comparison.csv"), paired)
        local.append(single_summary(stage, paired))
        keys.update(go(r) for r in a)
    individual, independent = angle_pairs.results(angle_pairs.OUT)
    compare_saved(angle_pairs.OUT / "summary.csv", independent)
    remaining = [r for r in individual if not int(r["new_within_one"])]
    check(
        len(keys) == 384 and keys.isdisjoint(map(go, individual)), "historical overlap"
    )
    n60 = next(r for r in independent if r["group"] == "60")
    summary = dict(
        total=len(keys) + len(individual),
        pass_two=sum(q["within_two"] for q in local[1:])
        + independent[0]["new_within_two"],
        pass_one=sum(q["within_one"] for q in local[1:])
        + independent[0]["new_within_one"],
        sixty_count=local[1]["n"] + n60["n"],
        sixty_within_one=local[1]["within_one"] + n60["new_within_one"],
    )
    return summary, dict(
        single_local=local, single_misses=remaining, single_generalization=independent
    )


if __name__ == "__main__":
    import json

    print(json.dumps(singles()[0]))
