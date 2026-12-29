"""Render local evidence. /usr/bin/python3 and Agg only."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
s = json.loads((root / "summary.json").read_text())
blue, orange, ink, muted = "#067D79", "#C45323", "#172F4B", "#536983"
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.edgecolor": "#dbe3eb",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "ytick.major.size": 0,
        "xtick.major.size": 0,
        "text.color": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "lines.solid_capstyle": "round",
    }
)
fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.1))
fig.subplots_adjust(
    left=0.062, bottom=0.117, right=0.97, top=0.817, hspace=0.62, wspace=0.19
)
fig.text(
    0.04,
    0.935,
    "P30W   /   高摩擦下能完成长转，短暂停顿后仍会失稳",
    size=21,
    weight="bold",
)
fig.text(
    0.04,
    0.888,
    "MuJoCo 3.3.7    ·    50 Hz 解析控制    ·    仅开发数据与合成指令    ·    G05 暂缓",
    color=muted,
    size=12,
)
for ax, title in zip(
    axes.flat,
    [
        "D07  高摩擦模型下的倾角  (°)",
        "首次静稳前后，左转再右转的角度变化  (°)",
        "松杆 600 ms 后相对实机的角差  (°)",
        "高摩擦短停重启，拒绝前的倾角  (°)",
    ],
):
    ax.grid(axis="y", color="#e9eff4")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=ink, fontsize=13, pad=10, weight="bold")


def curve(ax, path, start, color, label):
    with np.load(path) as z:
        ang = np.rad2deg(
            np.arccos(np.clip(-np.r_[z["down"][start:, 2], z["last_down"][2]], -1, 1))
        )
    x = np.arange(len(ang)) * 0.02
    ax.plot(x, ang, label=label, color=color, lw=1.6)
    ax.scatter(x[-1], ang[-1], s=26, color=color)
    return x[-1], ang[-1]


ax = axes[0, 0]
for folder, key, color, label in [
    ("result", "base", orange, "原版"),
    ("carrier", "carrier", blue, "候选"),
]:
    curve(ax, root / folder / f"D04_0.9_{key}.npz", 1810, color, label)
ax.axvline(9.96, color=muted, ls="--", lw=1)
ax.text(9.76, 37, "松杆", ha="right", color=muted)
ax.text(5.65, 46, "5.42 s 中止", color=orange)
ax.legend(frameon=False, loc="upper left", ncol=2)
ax.set(xlim=(0, 11.8), ylim=(0, 56), xlabel="起转后时间 (s)")
ax = axes[0, 1]
with (root / "carrier_scan/edge_pair.csv").open(encoding="utf-8-sig") as f:
    cases = [
        r
        for r in csv.DictReader(f)
        if (r["shape"], r["w"], r["mu"], r["sign"]) == ("step", "1.3", "0.9", "-1")
    ]
for action, color, title in [
    ("keep", orange, "保留相位"),
    ("forget", blue, "清除相位"),
]:
    vals = [abs(float(r["second_deg"])) for r in cases if r["action"] == action]
    ax.plot([60, 61], vals, lw=2, color=color, marker="o", ms=7, label=title)
    for i, y in enumerate(vals):
        ax.text(
            60 + i + (-0.03 if not i else 0.03),
            y,
            f"{y:.2f}",
            ha="right" if not i else "left",
            va="center",
            color=color,
        )
a, b = [abs(float(cases[i]["second_deg"])) for i in (0, 3)]
ax.plot([60, 61], [a, b], ls="--", color=ink, lw=1.2)
ax.text(60.18, 206.0, f"实际切换   {b - a:.2f}°", weight="bold")
ax.set(
    xticks=[60, 61],
    xticklabels=["60 拍 · 保留", "61 拍 · 清除"],
    xlim=(59.74, 61.26),
    ylim=(196, 219),
    xlabel="零速停顿长度 (每拍 20 ms)，图中为右转角绝对值",
)
ax.legend(frameon=False, ncol=2, loc="upper left")
ax = axes[1, 0]
for key, off, c, label in [
    ("base.7", -0.18, orange, "原版"),
    ("carrier.7", 0.18, blue, "候选"),
]:
    ax.bar(
        np.arange(5) + off,
        s["source"][key]["error600"],
        width=0.34,
        color=c,
        label=label,
    )
ax.set(
    xticks=range(5),
    xticklabels=["D02 短左", "D04 长左", "D05 长右", "D06 长左", "D07 长右"],
    ylim=(-14, 10),
    xlabel="名义摩擦 0.7，同窗仿真偏航增量减实机 IMU 增量",
)
ax.axhline(0, color=ink, lw=0.7)
ax.legend(frameon=False, ncol=2, loc="lower right")
ax = axes[1, 1]
for key, c, lab in [
    ("smooth", orange, "整形 · 停 39 拍"),
    ("step", blue, "直达 · 停 36 拍"),
]:
    t, y = curve(
        ax, root / "carrier_scan/failure" / f"{key}_carrier_as_is.npz", 0, c, lab
    )
    ax.text(
        t + (0.06 if key == "step" else -0.12),
        y,
        f"{t:.2f} s",
        color=c,
        ha="left" if key == "step" else "right",
    )
ax.legend(frameon=False, loc="upper left")
ax.set(xlim=(0, 4.9), ylim=(0, 57), xlabel="第二次起转后时间 (s)")
fig.text(
    0.04,
    0.028,
    "高摩擦取 μ = 0.9，仅为接触假设。D06、D07 主机导出不完整。倾角取控制器读取的重力方向，拒绝后无补值。",
    color=muted,
    size=10,
)
fig.savefig(root / "对照.png", dpi=142)
