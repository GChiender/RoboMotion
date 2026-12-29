"""G05 preflight only. Inspect a previously checked development profile; never train."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
import math
import re
from review import BASE, ROOT, rows, check, close
from catalog_view import labels
from delay_check import CONDITIONS, jobs, paired_mid
from preflight_card import read_report, assess

FILE = ROOT / "G05训练前复核.html"
TEMPLATE = ROOT / "mid_map.template.html"
QUEUES = tuple(CONDITIONS)
SURFACES = (0.5, 0.7, 0.9)
HISTORY = (("none", 0), ("same", 74), ("same", 75), ("opposite", 74), ("opposite", 75))
SCOPE = ("nominal", "one_ms", "all")


def inputs(n, mu, label):
    check(
        type(n) is int and 0 <= n < 200 and mu in SURFACES and label in QUEUES,
        "only development cases 0-199, listed surfaces and latency models",
    )


def table(label):
    a = rows(BASE / "delays" / ("mid_" + label + ".csv"))
    d = {(int(r["case"]), float(r["mu"])): r for r in a}
    check(
        len(a) == len(d) == 600
        and set(d) == set(product(range(200), SURFACES))
        and all(r["label"] == label for r in a),
        "missing observations",
    )
    return d


def replay(n, mu, label):
    inputs(n, mu, label)
    assess(read_report())
    (job,) = [j for j in jobs() if (j[0][0], j[0][2]) == (n, mu)]
    ref = table(label)[n, mu]
    out = paired_mid((label, job))
    check({k: str(v) for k, v in out.items()} == ref, "MuJoCo result or digest changed")
    return dict(
        matched=True,
        training=False,
        hardware=False,
        holdout=False,
        **out,
        goal_deg=float(job[1]["area_deg"]),
        final_deg=float(job[1]["area_deg"]) + float(out["angle_deg"]),
    )


def coverage():
    a = rows(BASE / "results/objective_common.csv")
    b = rows(BASE / "results/objective_cross.csv")
    totals = rows(BASE / "results/coverage.csv")
    seen = []
    for scope in SCOPE:
        group = a if scope == "nominal" else [r for r in b if r["scope"] == scope]
        ids = {
            (int(r["case"]), r["mode"], r["window"], int(r["sign"]))
            for r in group
            if int(r["strict"])
        }
        check(len(ids) == sum(int(r["strict"]) for r in group), "duplicated probes")
        (ref,) = [r for r in totals if r["metric"] == "strict" and r["scope"] == scope]
        c = Counter(k[0] for k in ids)
        check(
            len(ids) == int(ref["actions"])
            and len(c) == int(ref["profiles"])
            and (not seen or ids <= seen[-1]),
            "non-nested probe set",
        )
        seen.append(ids)
    return [Counter(r[0] for r in group) for group in seen]


def verify(a):
    check(
        len(a) == 200 and [r["case"] for r in a] == list(range(200)),
        "incomplete development cases",
    )
    check(
        {(r["rate"], r["history"], r["gap"], r["phase"]) for r in a}
        == {
            (rate, h, g, p)
            for rate, (h, g), p in product((-0.36, 0.36), HISTORY, range(20))
        },
        "bad grid",
    )
    fields = ("errors", "peaks")
    for r in a:
        check(
            r["n"] in range(150, 174)
            and len(r["coverage"]) == 3
            and 30 >= r["coverage"][0] >= r["coverage"][1] >= r["coverage"][2] >= 0,
            "action",
        )
        check(
            all(
                len(r[f]) == 3
                and all(
                    len(row) == 8 and all(math.isfinite(y) for y in row) for row in r[f]
                )
                for f in fields
            ),
            "incomplete cells",
        )
        check(all(0 <= v <= 1.3 for row in r["peaks"] for v in row), "rate limit")
    check(
        [sum(r["coverage"][i] > 0 for r in a) for i in range(3)] == [64, 16, 9],
        "strict diagnostics",
    )
    check(
        [sum(abs(r["errors"][i][0]) > 2 for r in a) for i in range(3)] == [65, 25, 50],
        "baseline changed",
    )
    return a


def records():
    assess(read_report())
    source = {(i, mu): (c, b) for (i, c, mu), b in jobs()}
    bank = [table(label) for label in QUEUES]
    counts = coverage()
    a = []
    for i in range(200):
        c, _ = source[i, 0.7]
        record = dict(
            case=i,
            rate=c["rate"],
            n=c["n"],
            history=c["history"],
            gap=c["gap"],
            phase=c["phase_index"],
            coverage=[g[i] for g in counts],
            errors=[],
            peaks=[],
        )
        for mu in SURFACES:
            config, b = source[i, mu]
            check(
                c == config
                and float(b["rate"]) == c["rate"]
                and int(b["n"]) == c["n"]
                and str(b["history"]) == c["history"],
                "mismatched source",
            )
            samples = [q[i, mu] for q in bank]
            for s in samples:
                check(
                    all(
                        s[k] == b[k]
                        for k in (
                            "case",
                            "history",
                            "rate",
                            "gap",
                            "n",
                            "block",
                            "raw_sha",
                            "mu",
                        )
                    )
                    and s["control_steps"] == b["steps"],
                    "mismatched replay",
                )
                check(
                    s["status"] == "ok"
                    and s["quiet"] == "1"
                    and all(s[k] == "0" for k in ("issue", "pre", "clips", "wheel")),
                    "failed physical check",
                )
                close(float(s["base_deg"]), float(b["error_deg"]), "base")
                close(
                    float(s["delta_deg"]),
                    float(s["angle_deg"]) - float(b["error_deg"]),
                    "delta",
                )
            record["errors"].append([float(s["angle_deg"]) for s in samples])
            record["peaks"].append([float(s["peak_rate"]) for s in samples])
        a.append(record)
    return verify(a)


def display(data):
    verify(data)
    command = str(ROOT / "mid_case.sh")
    check(
        re.fullmatch(r"/[a-zA-Z0-9._/-]+", command) and tuple(labels) == QUEUES,
        "unsafe invocation",
    )
    packet = json.dumps(
        dict(cases=data, queues=labels, script=command),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    source = TEMPLATE.read_text()
    check(source.count("%%PAYLOAD%%") == 1, "template")
    return source.replace("%%PAYLOAD%%", packet)


def main():
    parser = ArgumentParser(allow_abbrev=False, description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write", action="store_true")
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--case", type=int, choices=range(200), metavar="0..199")
    parser.add_argument("--mu", type=float, choices=SURFACES)
    parser.add_argument("--delay", choices=QUEUES)
    args = parser.parse_args()
    if args.case is not None:
        print(
            json.dumps(
                replay(args.case, args.mu or 0.7, args.delay or "nominal"),
                allow_nan=False, default=lambda v: v.item(),
            )
        )
        return
    if args.mu is not None or args.delay is not None:
        parser.error("expected --case")
    a = records()
    doc = display(a)
    if args.write:
        with FILE.open("x") as f:
            f.write(doc)
    else:
        check(FILE.read_text() == doc, "mismatched dashboard")
    print(len(a), "profiles", len(a) * 24, "conditions")


if __name__ == "__main__":
    main()
