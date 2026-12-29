"""Deterministic, offline index for the P30W simulation and preflight evidence."""

from argparse import ArgumentParser
from collections import Counter
import csv
from html.parser import HTMLParser
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import preflight_card as prior

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "verified"
OUT = ROOT / "P30W仿真与训练前检查.html"
LABELS = {
    "nominal": "名义时序",
    "hip_early": "髋轴 −1 ms",
    "hip_late": "髋轴 +1 ms",
    "thigh_late": "大腿 +1 ms",
    "calf_late": "小腿 +1 ms",
    "wheel_late": "轮轴 +1 ms",
    "all_late": "全轴 +1 ms",
    "all_4ms": "全轴 +4 ms",
}
SURFACES = ("0.5", "0.7", "0.9")
MEASURES = ("at_zero", "at100", "error")
check = prior.require


def source_data():
    with (BASE / "mid_times/profiles.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def decision(name):
    return json.loads((BASE / name / "decision.json").read_text())


def reduce_cases(data):
    stats = Counter(r["case"] for r in data)
    check(stats and len(set(stats.values())) == 1, "窗口覆盖")
    fails = Counter(r["case"] for r in data if abs(float(r["error"])) > 2)
    worst = max(data, key=lambda r: abs(float(r["error"])))
    values = [abs(float(r["error"])) for r in data]
    hist = [
        sum(lo < x <= hi for x in values)
        for lo, hi in [(-1, 1), (1, 2), (2, 3), (3, math.inf)]
    ]
    counts = [sum(abs(float(r[k])) > 2 for r in data) for k in MEASURES]
    check(
        sum(hist) == len(data) and sum(hist[2:]) == counts[-1] == sum(fails.values()),
        "误差分箱",
    )
    return dict(
        n=len(data),
        profiles=len(stats),
        conditions=next(iter(stats.values())),
        all_ok=len(stats) - len(fails),
        all_bad=sum(fails[i] == v for i, v in stats.items()),
        hist=hist,
        outside=counts,
        max_abs=max(values),
        mae=fmean(values),
        worst=dict(
            case=int(worst["case"]),
            mu=worst["mu"],
            label=worst["label"],
            rate=float(worst["rate"]),
            error=float(worst["error"]),
        ),
    )


def groups(trials):
    seen = set()
    directions = {}
    matrix = {}
    for r in trials:
        i = int(r["case"])
        mu, label = r["mu"], r["label"]
        angle = float(r["rate"])
        check(
            (i, mu, label) not in seen
            and abs(angle) == 0.36
            and directions.setdefault(i, angle) == angle
            and all(math.isfinite(float(r[k])) for k in MEASURES),
            "无效记录",
        )
        seen.add((i, mu, label))
        for key in product(
            ("all", "left" if angle > 0 else "right"), ("all", mu), ("all", label)
        ):
            matrix.setdefault("/".join(key), []).append(r)
    check(
        seen == set(product(range(200), SURFACES, LABELS))
        and sum(v > 0 for v in directions.values()) == 100
        and len(matrix) == 108,
        "数据缺失、重复或方向错配",
    )
    return {
        k: reduce_cases(sorted(v, key=lambda r: (int(r["case"]), r["mu"], r["label"])))
        for k, v in sorted(matrix.items())
    }


def prefix_check(a, b):
    j = int(a["start"])
    check(j == int(b["start"]) == 151, "首段时长")
    n = j + 50
    for field in (
        "request",
        "reference",
        "accepted",
        "yaw",
        "pos",
        "gyro",
        "down",
        "mit",
        "pre",
        "clips",
        "body",
        "normal",
    ):
        size = n * 40 if field in ("body", "normal") else n
        if field == "request":
            size = j
        x, y = a[field], b[field]
        check(
            min(len(x), len(y)) > size
            and np.isfinite(x[:size]).all()
            and np.array_equal(x[:size], y[:size]),
            "前序不一致 " + field,
        )
    check(
        not np.array_equal(a["request"][j:n], b["request"][j:n])
        and a["request"][n] == 0
        and b["request"][n] > 0
        and a["accepted"][n] != b["accepted"][n]
        and not np.array_equal(a["mit"][n], b["mit"][n]),
        "发零分界",
    )
    return dict(start=j, shared=n, samples=n * 40, request_diff=True)


def prior_comparison():
    with (
        np.load(
            BASE / "decision_runs/timed_0.9_-1.3_150_50.npz", allow_pickle=False
        ) as a,
        np.load(
            BASE / "decision_runs/angle_0.9_-1.3_150_50.npz", allow_pickle=False
        ) as b,
    ):
        prefix = prefix_check(a, b)
    with (BASE / "decision_runs/compare.csv").open(encoding="utf-8-sig") as f:
        subset = [
            r
            for r in csv.DictReader(f)
            if (r["mu"], r["r"], r["n"], r["m"]) == ("0.9", "-1.3", "150", "50")
            and r["mode"] in ("joined", "timed", "angle", "both")
        ]
    names = (
        "first_deg",
        "target_deg",
        "active_s",
        "end_deg",
        "error",
        "cycle_wz",
        "initial_wz",
        "v0",
        "deadline_deg",
    )
    motions = {r["mode"]: {k: float(r[k]) for k in names} for r in subset}
    check(
        len(motions) == len(subset) == 4
        and len({r["target_deg"] for r in subset}) == 1
        and all(
            math.isclose(
                v["end_deg"] - v["target_deg"], v["error"], rel_tol=0, abs_tol=1e-10
            )
            for v in motions.values()
        ),
        "相对角目标",
    )
    check(
        all(
            motions["timed"][k] == motions["angle"][k]
            for k in ("first_deg", "v0", "initial_wz", "deadline_deg")
        )
        and motions["both"]["first_deg"] != motions["angle"]["first_deg"],
        "重启前状态",
    )
    with (BASE / "results/bounded_comparison.csv").open(encoding="utf-8-sig") as f:
        pairs = list(csv.DictReader(f))
    check(
        len(
            {
                tuple(r[k] for k in ("shape", "mu", "r", "n", "pause", "m"))
                for r in pairs
            }
        )
        == len(pairs)
        == 8431,
        "接地配对",
    )

    def series(variable):
        values = [
            tuple(float(r[side + "_" + variable]) for side in ("original", "planned"))
            for r in pairs
        ]
        check(
            all(math.isfinite(v) and v >= 0 for row in values for v in row), "对照指标"
        )
        return values

    left = series("cycle_rl_20n")
    times = series("time_s")
    return dict(
        prefix=prefix,
        motions=motions,
        total=len(left),
        before=max(a for a, b in left),
        after=max(b for a, b in left),
        better=sum(b < a for a, b in left),
        raised=sum(b > a for a, b in series("cycle_all_n")),
        shift=sum(b > a for a, b in series("peak_xy")),
        mean_before=fmean(a for a, b in times),
        mean_after=fmean(b for a, b in times),
    )


def model():
    snap = prior.add_timing(prior.assess(prior.read_report()))
    final = decision("final")
    old = decision("solver_native_report")
    app = decision("entry/review_development")
    check(
        all(
            not any(v[k] for k in ("hardware", "holdout_read", "training"))
            for v in (old, app)
        ),
        "离线边界",
    )
    check(
        final["status"]
        == dict(
            allow_training=False, **{k: v for k, v in snap.items() if k != "timing"}
        ),
        "预检状态不一致",
    )
    t = snap["timing"]
    table = groups(source_data())
    for kind, ref in (("all", t), ("left", t["left"]), ("right", t["right"])):
        row = table[kind + "/all/all"]
        check(
            row["outside"][-1] == ref["above"]
            and row["all_ok"] == ref["all_pass"]
            and row["all_bad"] == ref["all_bad"]
            and table[kind + "/all/nominal"]["outside"][-1] == ref["nominal_bad"],
            "分组总数",
        )
    check(table["all/all/all"]["outside"] == t["at_stage"], "时点")
    a = final["acceptance"]["all"]
    dev = app["decision_inputs"]
    e = old["exported"]
    check(
        dev["decision"] is None
        and dev["original"]["count"] == final["acceptance"]["development"]["count"]
        and all(
            v["count"] == dev["original"]["count"] and v["fails"] > 0
            for v in dev["variants"].values()
        ),
        "候选状态",
    )
    check(
        a["pass2"] + a["fails"] == a["count"]
        and a["fails"] == a["angle_fail"]
        and e["conditions"] == 144
        and old["partial_separate"],
        "统计口径",
    )
    return dict(
        groups=table,
        queues=LABELS,
        static=dict(
            short=prior_comparison(),
            boots=snap["independent_boots"],
            needed=snap["required_boots"],
            samples=snap["new_samples"],
            updates=snap["committed_updates"],
            pairs=snap["episodes"],
            ticks=snap["control_ticks"],
            strict=t["strict"]["covered"],
            recovered=t["strict"]["recovered"],
            n=t["profiles"],
            count=a["count"],
            fails=a["fails"],
            peak=max(
                a[k + "_max"]
                for k in ("first_error", "short_error", "error", "late_error")
            ),
            rate=a["peak"],
            heading=a["heading"],
            single=final["single"],
            scenes=final["layouts"],
            entry=[
                dev["original"]["fails"],
                dev["variants"]["ramp"]["fails"],
                dev["variants"]["entry_room"]["fails"],
            ],
            entry_n=dev["original"]["count"],
            mae=e["mae"],
            span=e["max_range"],
            conditions=e["conditions"],
        ),
    )


class LinkReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in ("src", "href"):
                check(
                    tag == "a"
                    and k == "href"
                    and v
                    and Path(v).name == v
                    and (ROOT / v).is_file()
                    and (ROOT / v).resolve().parent == ROOT,
                    "本地结果链接",
                )
                self.links.append(v)


def check_links(html):
    reader = LinkReader()
    reader.feed(html)
    reader.close()
    check(len(set(reader.links)) >= 8, "结果入口不全")
    return reader.links


def build():
    s = (ROOT / "report_card.template.html").read_text()
    check(s.count("%%EVIDENCE%%") == 1, "模板")
    return s.replace(
        "%%EVIDENCE%%",
        json.dumps(
            model(), allow_nan=False, ensure_ascii=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    )


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = build()
    links = check_links(html)
    if args.write:
        with OUT.open("x", encoding="utf-8") as f:
            f.write(html)
    check(OUT.read_text() == html, "页面发生变动")
    print(OUT.name, len(html.encode()), len(links))
