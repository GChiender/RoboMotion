"""Rebuild the two-case diagnostic figure from checked, local simulation outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, DIM, RULE = "#152840", "#495f73", "#d6e0e9"
OLD, NEW, COMMON = "#b04a1d", "#00776e", "#3a5086"
BRANCHES = ("carrier", "forecast")


def read(branch, shape):
    substeps = (
        ROOT / f"torque/carrier/{shape}.csv"
        if branch == "carrier"
        else ROOT / f"forecast/substeps/forecast_{shape}.csv"
    )
    fields = [
        "t_ms",
        "lh_calf_margin_nm",
        "RL_N",
        "lh_calf_demand_nm",
        "lh_calf_cap_nm",
    ]
    data = np.genfromtxt(
        substeps, names=True, usecols=fields, encoding="utf-8-sig", delimiter=","
    )
    t, margin, normal, demand, cap = (data[f] for f in fields)
    np.testing.assert_array_equal(t, np.arange(960) * 0.5)
    np.testing.assert_allclose(margin, cap - np.abs(demand))
    folder = "first" if branch == "carrier" else "forecast"
    with np.load(ROOT / folder / f"{branch}_{shape}.npz", allow_pickle=False) as a:
        np.testing.assert_allclose(a["load"][:24, 2], normal.reshape(24, 40).mean(1))
        gravity_z = np.r_[a["down"][:, 2], a["last_down"][2]]
        tilt = np.rad2deg(np.arccos(np.clip(-gravity_z, -1.0, 1.0)))
        if branch == "carrier":
            assert len(a["cmd"]) < len(a["after"]) and gravity_z[-1] > -0.65
        else:
            assert len(a["cmd"]) == len(a["after"]) and a["clips"].sum() == 0
    return ((t, margin), (t, normal), (np.arange(len(tilt)) * 0.02, tilt))


def mark(ax, x, y, row, color, label):
    idx = np.argmin(y) if row == 0 else np.argmax(y)
    ax.scatter(x[idx], y[idx], s=44, color=color, edgecolors="white", zorder=5)
    if row == 0:
        return f"{label}  {y[idx]:+.2f} N·m   ·   {x[idx]:.0f} ms".replace("-", "−")
    if row == 1:
        return f"{label}  {y[idx]:.1f} N   ·   {x[idx]:g} ms"
    return f"{label}  {y[idx]:.2f}°"


def panel(ax, row, old, new):
    labels = ["左后小腿力矩余量  /  N·m", "左后轮法向力  /  N", "机身倾角  /  °"]
    stats = ["最小", "峰值", "峰值"]
    ax.set_ylabel(labels[row], color=INK, labelpad=10, fontsize=12)
    ax.set_xlabel("重启后时间  /  ms" if row < 2 else "重启后时间  /  s", color=DIM)
    if row < 2:
        ax.set_xticks(np.arange(0, 481, 60))
        ax.set_xlim(0, 480)
    else:
        ax.set_xlim(0, new[0][-1])
        ax.set_xticks(np.arange(int(new[0][-1]) + 1))
    if row == 0:
        ax.set_ylim(-12, 117)
        ax.set_yticks(np.arange(0, 111, 25))
        ax.axhspan(-12, 0, color="#ffe8e2")
        ax.axhline(0, color=OLD, lw=1)
    elif row == 1:
        ax.set_ylim(-15, 960)
        ax.set_yticks([0, 200, 400, 600, 800])
    else:
        ax.set_ylim(-1, 56)
        ax.set_yticks(np.arange(0, 51, 10))
    ax.grid(axis="y", lw=0.75, color=RULE)
    ax.set_axisbelow(True)
    ax.tick_params(colors=DIM, length=0, pad=6)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    for s in ("right", "top"):
        ax.spines[s].set_visible(False)
    if np.array_equal(old[1], new[1]):
        ax.plot(*old, color=COMMON, lw=1.6)
        title = mark(ax, *old, row, COMMON, "两线重合   ·   " + stats[row])
        ax.text(0, 1.065, title, transform=ax.transAxes, color=COMMON, fontsize=13)
    else:
        for x, sample, color, ls in ((0, old, OLD, (0, (5, 2))), (0.52, new, NEW, "-")):
            ax.plot(*sample, color=color, lw=1.6, ls=ls)
            title = mark(ax, *sample, row, color, stats[row])
            ax.text(x, 1.065, title, transform=ax.transAxes, color=color, fontsize=13)
    if row == 2:
        end = old[0][-1]
        ax.axvline(end, color=OLD, alpha=0.4, ls=":", lw=1.1)
        ax.text(
            end - 0.065 * new[0][-1],
            39,
            f"{end:.2f} s  触发姿态保护",
            color=OLD,
            fontsize=12,
            ha="right",
        )


def main():
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "font.size": 11, "text.color": INK}
    )
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.subplots_adjust(
        left=0.075, right=0.97, top=0.81, bottom=0.11, wspace=0.22, hspace=0.60
    )
    fig.text(
        0.036, 0.946, "P30W   高摩擦右转重启的支撑与稳定性", fontsize=23, weight="bold"
    )
    fig.text(
        0.036,
        0.905,
        "MuJoCo 仿真    /    摩擦系数 0.9    /    右转后再次右转    /    目标角速度 −1.30 rad/s",
        fontsize=13,
        color=DIM,
    )
    fig.legend(
        [
            Line2D([], [], color=color, lw=2.4, ls=style)
            for color, style in ((OLD, "--"), (NEW, "-"), (COMMON, "-"))
        ],
        ["原方案 carrier", "改进方案 forecast", "两线重合"],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.977),
        frameon=False,
        ncol=3,
        handlelength=2.2,
        columnspacing=1.5,
        fontsize=12,
    )
    fig.add_artist(Line2D([0.036, 0.97], [0.886, 0.886], color=RULE, lw=1.2))
    for col, (shape, heading) in enumerate(
        (
            ("step", "直达指令   ·   停 36 拍（720 ms）"),
            ("smooth", "整形指令   ·   停 39 拍（780 ms）"),
        )
    ):
        fig.text(
            axes[0, col].get_position().x0, 0.85, heading, fontsize=16, weight="bold"
        )
        before, after = (read(b, shape) for b in BRANCHES)
        for row, ax in enumerate(axes[:, col]):
            panel(ax, row, before[row], after[row])
    fig.add_artist(Line2D([0.036, 0.97], [0.045, 0.045], color=RULE, lw=1.2))
    fig.text(
        0.036,
        0.016,
        "前两行每 0.5 ms 取一次仿真值。余量等于 110 N·m 减去需求力矩的绝对值，红色区域表示超限。末行每 20 ms 取一次倾角，原方案曲线止于保护触发时刻。",
        fontsize=11,
        color=DIM,
    )
    fig.savefig(ROOT / "重启支撑.png", dpi=120, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
