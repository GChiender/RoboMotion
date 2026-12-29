"""Independently recompute all feedback inputs from five actor frames and check timing matches."""

from collections import defaultdict
from hashlib import sha256
import sys
import numpy as np
from causal_wheel import (
    LAW,
    CONDITIONS,
    BASE,
    ROOT,
    contract,
    rows,
    check,
    close,
    frozen,
    select,
    command,
    projection_check,
)
from objective import DRIFT, PARTS
from review import key, finite
from measure import tl

FLAGS = ("angle", "better_return", "joint", "strict")


def paired(old, r):
    for v in [old, r]:
        check(int(v["issue"]) == 0, "interrupted replay")
        check(
            np.isfinite(
                [
                    float(v[k])
                    for k in "goal final discounted_return peak_error peak_xy tilt".split()
                ]
            ).all(),
            "invalid motion",
        )
    close(float(r["goal"]), float(old["goal"]), "changed goal")
    a, b = [abs(float(u["final"]) - float(u["goal"])) for u in (old, r)]
    da = a - b
    dr = float(r["discounted_return"]) - float(old["discounted_return"])
    dp, dx, dt = [
        float(old[x]) - float(r[x]) for x in ("peak_error", "peak_xy", "tilt")
    ]
    joint = da > DRIFT and dr > DRIFT
    return dict(
        base_error=a,
        abs_error=b,
        angle_gain=da,
        return_gain=dr,
        peak_gain=dp,
        xy_gain=dx,
        tilt_gain=dt,
        angle=int(da > DRIFT),
        better_return=int(dr > DRIFT),
        joint=int(joint),
        strict=int(joint and min(dp, dx, dt) >= -DRIFT),
    )


def coverage(records, count):
    groups = defaultdict(dict)
    for row in records:
        l = groups[row["case"]]
        k = (row["label"], row["mu"])
        check(k not in l, "duplicate evaluation")
        l[k] = row
    check(bool(groups), "empty data")
    keys = next(iter(groups.values())).keys()
    check(
        len(keys) == count and all(g.keys() == keys for g in groups.values()),
        "condition mismatch",
    )
    values = [list(g.values()) for g in groups.values()]
    return dict(
        cases=len(groups),
        conditions=count,
        **{n: sum(all(q[n] for q in t) for t in values) for n in FLAGS},
        angle_gain_005=sum(min(q["angle_gain"] for q in t) >= 0.05 for t in values),
    )


def compare_episode(x, raw, applied):
    check(
        x.shape[-4:] == (3, 18, 5, 7) and x.dtype == np.float32, "five-frame encoding"
    )
    check(np.array_equal(x[..., 1:, :4, :], x[..., :-1, 1:, :]), "wrong sensor overlap")
    check(np.all(x[..., 0, :, :] == x[..., :1, 0, :, :]), "pre-feedback mismatch")
    check(np.all(x[..., 6] == x[..., :1, :, :, 6]), "changed scalar")
    for j, law in enumerate(LAW):
        close(command(x[..., j, :, :, :], law), raw[..., j, :, :], law)
    projection_check(raw, applied)


def summarize(records):
    a = np.array([r["angle_gain"] for r in records])
    return dict(
        count=len(records),
        **{n: sum(r[n] for r in records) for n in FLAGS},
        worsened=int((a < -DRIFT).sum()),
        both_worse=sum(
            r["angle_gain"] < -DRIFT and r["return_gain"] < -DRIFT for r in records
        ),
        mean_before=np.mean([r["base_error"] for r in records]),
        mean_after=np.mean([r["abs_error"] for r in records]),
        better_by_005=int((a >= 0.05).sum()),
        worse_by_005=int((a <= -0.05).sum()),
        max_better=a.max(),
        max_worse=-a.min(),
        outside_two=sum(r["abs_error"] > 2.0 for r in records),
        return_gain=np.mean([r["return_gain"] for r in records]),
    )


def audit(folder=BASE / "wheel_rule", labels=CONDITIONS):
    template = frozen()
    baseline = select(
        [r for r in rows(BASE / "objective/runs.csv") if r["mode"] == "none"],
        "case mu",
        [(i, mu) for i, c, mu in template],
    )
    with np.load(BASE / "contact/lag.npz", allow_pickle=False) as f:
        reference = f["samples"]
    assert reference.shape == (600, 111, 38)
    deltas = []
    tot = 0
    replayed = 0
    for label in labels:
        lookup = select(
            rows(folder / (label + ".csv")),
            "label case mu law",
            [(label, i, mu, r) for i, c, mu in template for r in LAW],
        )
        delay = select(
            rows(BASE / "delays" / ("mid_" + label + ".csv")),
            "case mu",
            [(i, mu) for i, c, mu in template],
        )
        with np.load(folder / (label + ".npz"), allow_pickle=False) as f:
            x, raw, y = map(f.__getitem__, ("sensor", "raw", "applied"))
        check(
            x.shape == (600, 3, 18, 5, 7) and raw.shape == y.shape == (600, 3, 18, 16),
            "wheel measurements",
        )
        compare_episode(x, raw, y)
        if label == "nominal":
            expected = reference[:, 14:36, :6].copy()
            expected[:, :, :3] *= 0.25
            check(
                np.array_equal(x[:, 0, :, -1, :6], expected[:, 4:].astype(np.float32))
                and np.array_equal(
                    x[:, 0, 0, :4, :6], expected[:, :4].astype(np.float32)
                ),
                "mismatched feedback ages",
            )
        for j, (i, c, mu) in enumerate(template):
            a = str(i), str(mu)
            seq = contract.shape(contract.source(c))
            ref = delay[a]
            check(
                ref["status"] == "ok" and ref["issue"] == "0" and ref["label"] == label,
                "invalid actuator reference",
            )
            check(
                np.array_equal(x[j, 0, :, -1, -1], seq[-93:-75].astype(np.float32))
                and np.array_equal(x[j, 0, 0, :4, -1], seq[-97:-93].astype(np.float32)),
                "different turn",
            )
            old = lookup[label, *a, "zero"]
            close(
                float(old["final"]) - float(old["goal"]),
                float(ref["angle_deg"]),
                "baseline under delay",
            )
            if label == "nominal":
                for f in (
                    "goal",
                    "final",
                    "discounted_return",
                    "peak_xy",
                    "tilt",
                    "peak_error",
                    *PARTS,
                ):
                    close(float(baseline[a][f]), float(old[f]), "original " + f)
            for ix, law in enumerate(LAW):
                r = lookup[label, *a, law]
                check(
                    r["history"] == str(c["history"])
                    and r["gap"] == str(c["gap"])
                    and r["rate"] == str(c["rate"]),
                    "unmatched preset",
                )
                check(
                    r["sha"]
                    == sha256(
                        x[j, ix].tobytes() + raw[j, ix].tobytes() + y[j, ix].tobytes()
                    ).hexdigest(),
                    "unmatched feedback file",
                )
                check(
                    int(r["replayed"]) == int(label == "nominal" and ix != 0),
                    "missing replay",
                )
                check(
                    r["quiet"] == "1"
                    and not any(finite(r, "pre wheel clips issue"))
                    and 0.0 <= float(r["peak_rate"]) <= 1.3,
                    "failed physics",
                )
                close(sum(finite(r, " ".join(PARTS))), float(r["total"]), "wrong score")
                tot += 1
                replayed += int(r["replayed"])
                if law == "zero":
                    continue
                s = raw[j, ix, :, 12]
                deltas.append(
                    dict(
                        label=label,
                        case=i,
                        mu=mu,
                        law=law,
                        history=c["history"],
                        rate=c["rate"],
                        gap=c["gap"],
                        reversals=int((s[1:] * s[:-1] < 0).sum()),
                        slew=int(
                            (abs(0.15 * np.tanh(s) - y[j, ix, :, 12]) > 1.0e-10).sum()
                        ),
                        **paired(old, r),
                    )
                )
    counts = []
    for law in LAW[1:]:
        subset = [r for r in deltas if r["law"] == law]
        for name in ("nominal", "one_ms", "all"):
            names = {
                "nominal": CONDITIONS[:1],
                "one_ms": CONDITIONS[:-1],
                "all": CONDITIONS,
            }[name]
            if not set(names) <= set(labels):
                continue
            items = [r for r in subset if r["label"] in names]
            counts.append(dict(law=law, scope=name, **coverage(items, 3 * len(names))))
    means = []
    for tag in [*labels, "all"]:
        for law in LAW[1:]:
            for surf in ["all", 0.5, 0.7, 0.9]:
                sub = [
                    r
                    for r in deltas
                    if (tag == "all" or r["label"] == tag)
                    and r["law"] == law
                    and (surf == "all" or r["mu"] == surf)
                ]
                means.append(dict(label=tag, law=law, mu=surf, **summarize(sub)))
    data = dict(
        total=tot,
        replayed=replayed,
        conditions=len(labels),
        coverage=counts,
        means=[
            r for r in means if r["label"] in ("nominal", "all") and r["mu"] == "all"
        ],
    )
    return data, dict(
        feedback_pairs=deltas, feedback_stable=counts, feedback_means=means
    )


if __name__ == "__main__":
    d, t = audit(labels=tuple(sys.argv[1:]) or CONDITIONS)
    print(d)
