"""Draw the 17 high-friction rejected cases with explicit observation windows."""

from pathlib import Path
import csv
import sys
import math

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent
BRAKE = sys.argv[1:] == ["--brake"]
RUN, BRANCH = ("brake", "brake_contact") if BRAKE else ("final", "transition")
OLD, NEW = "#BC6535", "#00766D"
INK, LIGHT, LINE = "#122942", "#415772", "#D7E0E7"
GROUPS = [("step", list(range(6, 14))), ("smooth", [4, 6, *range(10, 17)])]


def blocks():
    with (ROOT / RUN / "focus/paired.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    cases = {}
    for row in rows:
        key = row["shape"], int(row["pause"]), row["branch"]
        if key in cases:
            raise ValueError(f"Duplicate case {key}")
        cases[key] = row
    for shape, gaps in GROUPS:
        old = [cases[shape, p, "forecast"] for p in gaps]
        new = [cases[shape, p, BRANCH] for p in gaps]
        for a, b in zip(old, new):
            assert a["outcome"] == "attitude_reject" and not a["error"]
            assert float(a["refusal_ms"]) >= 480
            assert b["outcome"] == "complete" and a["target"] == b["target"]
            assert float(b["target"]) < 0
            assert math.isclose(
                float(b["angle"]) - float(b["target"]), float(b["error"]), abs_tol=1e-8
            )
            for r in [a, b]:
                assert (
                    0
                    <= float(r["early_peak"])
                    == float(r["early_RL"])
                    <= float(r["peak"])
                    == float(r["RL"])
                )
        yield gaps, old, new


def layout(ax, indices, gaps, row):
    ax.set_axisbelow(True)
    ax.yaxis.grid(color=LINE, lw=0.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=LIGHT, labelsize=11, pad=5)
    ax.set_xlim(-0.55, len(gaps) - 0.45)
    ax.set_xticks(indices, [str(p) for p in gaps])
    if row == 0:
        ax.set_ylim(-2.6, 2.8)
        ax.set_yticks(np.arange(-2, 3))
        ax.axhline(0, color=LIGHT, lw=1.1, zorder=3)
    else:
        ax.set_ylim(0, 1250 if row == 1 else 1830)
        ax.set_yticks(
            [0, 300, 600, 900, 1200] if row == 1 else [0, 400, 800, 1200, 1600]
        )
    if row == 2:
        ax.set_xlabel("重启前连续零速请求（拍）", fontsize=12, color=LIGHT, labelpad=8)


def draw():
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.unicode_minus": True,
            "font.size": 11,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(18, 12.6))
    fig.subplots_adjust(
        left=0.068, right=0.974, top=0.814, bottom=0.147, wspace=0.15, hspace=0.54
    )
    fig.text(0.032, 0.944, "P30W   高摩擦短停后再次右转", fontsize=23, weight="bold")
    fig.text(
        0.032,
        0.900,
        "MuJoCo 仿真     /     摩擦系数 0.9     /     目标角速度 −1.30 rad/s     /     17 条旧版失稳记录，新版均完成",
        color=LIGHT,
        fontsize=13,
    )
    fig.legend(
        [Patch(facecolor=OLD), Patch(facecolor=NEW)],
        ["旧版 forecast（至拒绝）", f"新版 {BRANCH}（至结束）"],
        ncol=2,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.977),
        fontsize=13,
        handlelength=1.45,
        columnspacing=1.8,
    )
    fig.add_artist(plt.Line2D([0.032, 0.975], [0.88, 0.88], lw=1.2, color=LINE))
    titles = ["直达指令   ·   8 条", "整形指令   ·   9 条"]
    labels = ["新版停稳转角误差（°）", "左后轮法向力峰值（N）", "左后轮法向力峰值（N）"]
    for j, (gaps, old, new) in enumerate(blocks()):
        ix = np.arange(len(gaps))
        ax = axes[0, j]
        ax.set_title(
            titles[j] + "     |     " + labels[0],
            loc="left",
            fontsize=15,
            pad=14,
            weight="bold",
            color=INK,
        )
        bars = ax.bar(ix, [float(v["error"]) for v in new], width=0.57, color=NEW)
        ax.bar_label(
            bars,
            labels=[f"{float(v['error']):+.2f}".replace("-", "−") for v in new],
            padding=4,
            fontsize=11,
            color=NEW,
            weight="bold",
        )
        for i, key in enumerate(["early_peak", "peak"], start=1):
            a = axes[i, j]
            title = "重启后前 480 ms" if i == 1 else "重启后全记录（旧版提前截断）"
            a.set_title(
                title + "   ·   " + labels[i],
                loc="left",
                fontsize=14,
                pad=14,
                weight="bold",
                color=INK,
            )
            for dx, items, color in [(-0.205, old, OLD), (0.205, new, NEW)]:
                y = [float(v[key]) for v in items]
                bars = a.bar(ix + dx, y, width=0.37, color=color)
                a.bar_label(
                    bars,
                    labels=[f"{value:.0f}" for value in y],
                    fontsize=9.4,
                    padding=3,
                    color=color,
                    weight="bold",
                )
        for i in range(3):
            layout(axes[i, j], ix, gaps, i)
    fig.add_artist(plt.Line2D([0.032, 0.975], [0.081, 0.081], lw=1.2, color=LINE))
    fig.text(
        0.032,
        0.052,
        "每拍 20 ms，物理步长 0.5 ms。横轴按停顿类别排列，整形组拍数不连续。新版误差为停稳转角减外部角速度请求积分，正值表示少转，负值表示多转。",
        fontsize=11.8,
        color=LIGHT,
    )
    fig.text(
        0.032,
        0.020,
        "旧版均触发姿态保护，无停稳角。前 480 ms 两版均完整。全记录峰值按各自观测时长计算，旧版止于拒绝时刻，不能视为同长对照。",
        fontsize=11.8,
        color=LIGHT,
    )
    fig.savefig(
        ROOT / ("17条接地复核.png" if BRAKE else "17条短停复核.png"),
        dpi=120,
        facecolor="white",
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
