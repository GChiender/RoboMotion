"""Offline browser for the measured double-turn windows. No server or external requests."""

import argparse, json, math, re
from pathlib import Path
from review import BASE, ROOT, check, rows
from delay_check import CONDITIONS

labels = dict(
    zip(
        CONDITIONS,
        (
            "名义",
            "髋提前 1 ms",
            "髋延后 1 ms",
            "大腿延后 1 ms",
            "小腿延后 1 ms",
            "轮延后 1 ms",
            "全轴延后 1 ms",
            "全轴延后 4 ms",
        ),
        strict=True,
    )
)
fields = "case scope groups label sign mu r n g m first_goal last_goal first_s active_s first_error gap_turn short_error error late_error relative_error heading peak wheel_max cycle_rl_20n rl_peak max_xy late_last_ms pass1 pass05 fail all_angles unsettled blocked over angle_fail held_tick interior_steps area_veto".split()
FILE = ROOT / "转向仿真复核.html"
template = ROOT / "catalog.template.html"


def encode(a):
    records = []
    seen = set()
    for r in a:
        check(
            re.fullmatch(
                r"(focus|short|mirror|dev|stress|new|extra)-[0-9]{5}", r["case"]
            )
            and r["case"] not in seen,
            "invalid row id",
        )
        check(
            r["label"] in labels
            and r["scope"] in ("development", "new", "extra")
            and all(
                v in ("focus", "short", "mirror", "dev", "stress", "new", "extra")
                for v in r["groups"].split()
            ),
            "invalid categories",
        )
        row = [r[f] for f in fields[:4]]
        for k in fields[4:]:
            x = float(r[k])
            check(math.isfinite(x), k)
            row.append(int(x) if x.is_integer() else x)
        seen.add(r["case"])
        records.append(row)
    return dict(fields=fields, labels=labels, rows=records)


def compose(a, partial=False):
    payload = encode(a)
    source = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    path = str(ROOT / "simulate.sh")
    check(re.fullmatch(r"/[a-zA-Z0-9._/-]+", path), "unsafe command path")
    return (
        template.read_text()
        .replace("%%COMMAND%%", path)
        .replace("%%SCOPE%%", "只含开发样例" if partial else "按输入与时序去重")
        .replace("%%DATA%%", source)
    )


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", type=Path)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.preview:
        from joint_guard import data
        from motion_catalog import build

        a = build(
            {
                k: data(BASE / ("fading_" + k))
                for k in ("focus", "short", "mirror", "stress")
            }
        )
        html = compose(a, True)
        args.preview.write_text(html)
    else:
        a = rows(BASE / "final/catalog.csv")
        check(len(a) == 26366, "missing simulations")
        html = compose(a)
        if args.check:
            check(html == FILE.read_text(), "dashboard mismatch")
        else:
            with FILE.open("x") as f:
                f.write(html)
    print(len(a), sum(int(r["fail"]) for r in a), len(html))


if __name__ == "__main__":
    main()
