"""Audit full friction-by-queue coverage on each preregistered supplementary motion."""

from collections import defaultdict
from math import isfinite
from delay_check import CONDITIONS
from review import check
from guard_review import ident
from queue_plan import inputs

WINDOWS = {
    "first": "first_error",
    "1.5": "short_error",
    "4": "error",
    "10": "late_error",
}


def compare(d):
    """One result per input command, plus every rejected queue paired with its nominal replay."""
    motions = defaultdict(dict)
    mu = set()
    failures = []
    pairs = {}
    scope = d[0]["scope"]
    check(scope in ("new", "extra"), "development is not a complete crossed design")
    seen = set()
    for r in d:
        label, (sign, u, v, n, g, m) = ident(r)
        key = (sign, v, n, g, m)
        check(
            r["case"] not in seen
            and r["scope"] == scope
            and (u, label) not in motions[key],
            "duplicate or mixed group",
        )
        seen.add(r["case"])
        mu.add(u)
        err = {t: abs(float(r[f])) for t, f in WINDOWS.items()}
        fail = int(r["fail"])
        high = max(err.values())
        check(
            all(isfinite(y) for y in err.values())
            and fail in (0, 1)
            and int(r["angle_fail"]) == int(high > 2)
            and int(r["pass1"]) == int(not fail and high <= 1)
            and (high <= 2 or fail),
            "inconsistent windows",
        )
        motions[key][u, label] = r
        if label == "nominal":
            pairs[(key, u)] = r
    check(len(mu) == 4, "expected four friction values")
    design = {(u, label) for u in mu for label in CONDITIONS}
    for matrix in motions.values():
        check(matrix.keys() == design, "incomplete paired timing matrix")
    fixed = []
    rejected = set()
    for r in d:
        label, (s, u, v, n, g, m) = ident(r)
        k = (s, v, n, g, m)
        if not int(r["fail"]):
            continue
        other = pairs[k, u]
        rejected.add((k, u))
        err = {t: abs(float(r[f])) for t, f in WINDOWS.items()}
        failures.append(
            dict(
                case=r["case"],
                scope=scope,
                sign=s,
                r=v,
                n=n,
                g=g,
                m=m,
                mu=u,
                label=label,
                first_failure=next((t for t, h in err.items() if h > 2), "other"),
                peak_abs=max(err.values()),
                **{f: float(r[f]) for f in WINDOWS.values()},
                nominal=other["case"],
                nominal_fail=int(other["fail"]),
                nominal_at10=float(other["late_error"]),
                diff_at10=float(r["late_error"]) - float(other["late_error"]),
            )
        )

    def worst(r):
        return max(abs(float(r[f])) for f in WINDOWS.values())

    for (s, v, n, g, m), matrix in motions.items():
        a = list(matrix.values())
        nominal = [r for r in a if r["label"] == "nominal"]
        lower = max(nominal, key=worst)
        high = max(a, key=worst)
        fixed.append(
            dict(
                scope=scope,
                sign=s,
                r=v,
                n=n,
                g=g,
                m=m,
                count=len(a),
                violations=sum(int(r["fail"]) for r in a),
                nominal_violations=sum(int(r["fail"]) for r in nominal),
                within1=min(int(r["pass1"]) for r in a),
                nominal_within1=min(int(r["pass1"]) for r in nominal),
                worst_id=high["case"],
                max_abs=worst(high),
                nominal_id=lower["case"],
                max_abs_nominal=worst(lower),
            )
        )
    stats = dict(
        rows=len(d),
        motions=len(fixed),
        pairs=len(pairs),
        failed_pairs=len(rejected),
        masked_pairs=sum(not int(pairs[k]["fail"]) for k in rejected),
        fails=len(failures),
        nominal_fails=sum(int(r["fail"]) for r in pairs.values()),
        late_only=sum(f["first_failure"] == "10" for f in failures),
        passes=sum(not r["violations"] for r in fixed),
        passes1=sum(r["within1"] for r in fixed),
        passes_nominal=sum(not r["nominal_violations"] for r in fixed),
        passes_nominal1=sum(r["nominal_within1"] for r in fixed),
        masked_movements=sum(
            int(not r["nominal_violations"] and r["violations"] > 0) for r in fixed
        ),
    )
    return stats, failures, fixed


def analyze(records):
    out, bad, commands = {}, {}, []
    for tag in ("new", "extra"):
        d = [r for r in records if r["scope"] == tag]
        check(
            [ident(r) for r in d] == inputs(tag),
            "crossed design differs from frozen inputs",
        )
        out[tag], issues, comparison = compare(d)
        check(len(comparison) == 160 and len(d) == 5120, "unexpected grid")
        for r in issues:
            check(r["case"] not in bad, "duplicate case")
            bad[r["case"]] = r
        commands.extend(comparison)
    return out, list(bad.values()), commands
