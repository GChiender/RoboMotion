"""Render a local comparison directly from audited time series (no GUI)."""

from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "verified/focus"
with (DATA / "paired.csv").open(encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 10,
        "axes.unicode_minus": False,
        "text.color": "#17334A",
        "axes.labelcolor": "#17334A",
        "xtick.color": "#485D70",
        "ytick.color": "#485D70",
    }
)
fig, aa = plt.subplots(2, 2, figsize=(13, 8.6))
fig.subplots_adjust(
    top=0.81, bottom=0.15, left=0.085, right=0.967, wspace=0.19, hspace=0.50
)
fig.text(0.044, 0.936, "P30W   /   制动未结束时的短停重启", size=20, weight="bold")
fig.text(
    0.044,
    0.89,
    "MuJoCo   ·   摩擦系数 0.9   ·   横轴起点为第二段请求   ·   受理加速度限值 5 rad/s²",
    size=11,
    color="#485D70",
)
for ax in aa.flat:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8E4E9", lw=0.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4)
    ax.margins(x=0.02)
colors = ["#B76930", "#07756D"]
for k, (b, lab) in enumerate([("brake_contact", "上轮"), ("integrated", "本轮")]):
    color = colors[k]
    rev = next(
        v
        for v in data
        if v["group"] == "reversal"
        and v["branch"] == b
        and v["rate"] == "-1.3"
        and v["mu"] == "0.9"
    )
    with np.load(DATA / rev["record"]) as d:
        t = np.arange(len(d["yaw"])) * 0.02
        if not k:
            aa[0, 0].plot(
                t,
                np.degrees(np.r_[0, np.cumsum(d["after"][:-1]) * 0.02]),
                ls="--",
                color="#617488",
                label="请求积分",
                lw=1.6,
            )
            aa[0, 1].plot(
                t,
                d["accepted"][:, 2],
                ls="--",
                color="#617488",
                label="受理转速",
                lw=1.6,
            )
        aa[0, 0].plot(
            t,
            np.degrees(np.unwrap(d["yaw"]) - d["yaw"][0]),
            color=color,
            label=lab,
            lw=2.3,
        )
        aa[0, 1].plot(t, d["gyro"][:, 2], color=color, label=lab, lw=1.5)
    for j, (group, key, scale) in enumerate(
        [("direct", "early_rl_n", 1), ("shaped", "peak_xy_m", 100)]
    ):
        sel = [v for v in data if v["group"] == group and v["branch"] == b]
        x = np.arange(len(sel))
        ax = aa[1, j]
        ax.bar(
            x + (k - 0.5) * 0.38,
            [float(v[key]) * scale for v in sel],
            0.36,
            color=color,
        )
        ax.set_xticks(x, [v["pause"] for v in sel])
for i, ax in enumerate(aa[0]):
    ax.axvline(3, color="#98ABB6", lw=1, ls=":")
    ax.legend(
        frameon=False, ncol=3, loc="upper left" if not i else "lower right", fontsize=9
    )
    ax.set_xlabel("时间  /  s")
    ax.set_xlim(0, 4.5)
for ax in aa[1]:
    ax.set_xlabel("停顿拍数  /  每拍 20 ms")
for ax, title in zip(
    aa.flat,
    [
        "停 20 ms 右转接左转   ·   累计转角 (°)",
        "同一次换向   ·   陀螺角速度 (rad/s)",
        "直达 8 条   ·   首 480 ms 左后轮峰值 (N)",
        "整形 9 条   ·   平面最大偏移 (cm)",
    ],
):
    ax.set_title(title, loc="left", pad=13, weight="bold", size=13, color="#17334A")
aa[0, 0].set_ylim(-32, 267)
aa[0, 1].set_ylim(-1.75, 2.1)
for k, text in enumerate(["上轮 brake_contact", "本轮 Joined"]):
    fig.text(
        0.74, 0.957 - k * 0.043, "■  " + text, color=colors[k], size=12, weight="bold"
    )
fig.text(
    0.045,
    0.068,
    "竖虚线为第二段松杆时刻。两版外部请求和受理速度相同，本轮用差速轮反馈追回角差，仿真机身角速度峰值上升。",
    size=10.5,
)
fig.text(
    0.045,
    0.033,
    "下排是两组右转续右转。左图只统计重启首窗，全段最坏峰值略升。右图为相对重启起点的最大平面距离。",
    size=10.5,
)
fig.savefig(ROOT / "短停复验.png", dpi=120, facecolor="white")
