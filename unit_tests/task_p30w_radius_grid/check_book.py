"""Read-only Excel validation against the full-precision trajectory results and a paired CSV."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
rows = sorted(
    json.loads((ROOT / "run/results.json").read_text()),
    key=lambda r: (abs(r["w"]), r["v"], -r["w"]),
)


def values(left, r):
    v, w = left["v"], left["w"]
    assert v == r["v"] and w == -r["w"]
    q = v / w
    if not left["valid"]:
        assert not r["valid"] and w == 0.1
        return [v, w, q] + ["—"] * 7 + ["角度不足"] + ["—"] * 4
    a, b = left["fitted_m"], r["fitted_m"]
    return [
        v,
        w,
        q,
        a,
        a - q,
        a / q - 1,
        b,
        b - q,
        b / q - 1,
        abs(a - b),
        "可辨",
        abs(a / q - 1),
        abs(b / q - 1),
        abs(a - q),
        abs(b - q),
    ]


pairs = [values(left, r) for left, r in zip(rows[::2], rows[1::2])]


def summary(i):
    data = pairs[10 * i : 10 * i + 10] if i < 7 else pairs
    data = [r for r in data if r[10] == "可辨"]
    start = [(i + 1) / 10 if i < 7 else "全部有效档", len(data) * 2]
    if not data:
        return start + ["—"] * 6
    c, d, e, f, g = [[r[j] for r in data] for j in [11, 12, 13, 14, 9]]
    return start + [mean(c), mean(d), mean(c + d), mean(e + f), max(c + d), mean(g)]


def check(x):
    w = load_workbook(x, data_only=True)
    assert w.sheetnames == ["误差概览", "半径对照", "逐次记录"]
    s, p, t = w.worksheets
    assert not [a.coordinate for sh in w for r in sh for a in r if a.data_type == "e"]
    n = 0

    def match(sh, i, j, v):
        nonlocal n
        a = sh.cell(i, j)
        if isinstance(v, (int, float)):
            assert isinstance(a.value, (int, float)) and math.isclose(
                v, a.value, rel_tol=1e-10, abs_tol=1e-10
            ), (sh.title, a.coordinate, a.value, v)
        else:
            assert v == a.value, (sh.title, a.coordinate, a.value, v)
        n += 1

    for i, r in enumerate(rows, 6):
        expected = [
            r["name"],
            "左转" if r["w"] > 0 else "右转",
            r["v"],
            r["w"],
            "可辨" if r["valid"] else "角度不足",
            r.get("fitted_m"),
            r["speed_m_s"],
            r["yaw_rate_rad_s"],
            r["body_deg"],
            r.get("arc_deg"),
            r["window_s"],
            r["n"],
            r.get("rmse_mm"),
            "达到 60 秒" if r["stop_cmd_ms"] == 60000 else "达到目标角",
        ]
        for j, v in enumerate(expected, 1):
            match(t, i, j, v)
    for i, row in enumerate(pairs):
        for j, v in enumerate(row, 1):
            match(p, i + 6, j, v)
        for r, k in [(18, 5), (31, 8)]:
            match(s, r + i % 10, 2 + i // 10, row[k])
            match(s, r + i % 10, 1, row[0])
            match(s, r - 1, 2 + i // 10, row[1])
    for i in range(8):
        for j, v in enumerate(summary(i), 1):
            match(s, i + 6, j, v)
    print(x.name, "correct", n, "checks. Frozen panes", p.freeze_panes, t.freeze_panes)


for x in sys.argv[1:]:
    check(Path(x))
out = Path(sys.argv[1]).parent
with (out / "P30W左右转弯70组.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "前进速度_m_s",
            "角速度幅值_rad_s",
            "理论半径_m",
            "左转仿真半径_m",
            "左转偏差_m",
            "左转相对偏差_%",
            "右转仿真半径_m",
            "右转偏差_m",
            "右转相对偏差_%",
            "左右半径绝对差_m",
            "状态",
            "左转实际偏航率_rad_s",
            "右转实际偏航率_rad_s",
        ]
    )
    for i, r in enumerate(pairs):
        writer.writerow(
            [
                ("" if v == "—" else v)
                if isinstance(v, str)
                else round(v * (100 if j in (5, 8) else 1), 8)
                for j, v in enumerate(r[:11])
            ]
            + [rows[2 * i]["yaw_rate_rad_s"], rows[2 * i + 1]["yaw_rate_rad_s"]]
        )
data = list(csv.reader((out / "P30W左右转弯70组.csv").open(encoding="utf-8-sig")))
assert (
    len(data) == 71
    and all(len(a) == 13 for a in data)
    and sum(not a[3] for a in data) == 10
)
print("CSV 70 rows, 10 unidentifiable pairs")
