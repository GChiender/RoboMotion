from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
data = here / "verified"
plt.rcParams.update(
    {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11}
)
ink = "#162f43"
muted = "#445d71"
red = "#bd522c"
blue = "#1364a5"
teal = "#008275"
fig = plt.figure(figsize=(12, 8.1), dpi=135, facecolor="white")
fig.text(
    0.075,
    0.936,
    "换向时限制机身角速度，完成目标角需要延长动作",
    color=ink,
    fontsize=20,
    weight="bold",
)
fig.text(
    0.075,
    0.891,
    "P30W  /  MuJoCo 开发仿真     ·     右转后停 20 ms 再左转     ·     摩擦系数 0.9     ·     从换向请求起计时",
    color=muted,
)
gs = fig.add_gridspec(
    2, 2, left=0.078, right=0.964, top=0.794, bottom=0.12, hspace=0.51, wspace=0.25
)
a, b, c, d = [fig.add_subplot(s) for s in gs]
for ax in [a, b, c, d]:
    ax.grid(axis="y", color="#dbe4ea", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9cb0bb")
    ax.tick_params(length=0, pad=7, labelsize=10, colors=muted)
    ax.set_axisbelow(True)
for ax, txt in zip(
    [a, b, c, d],
    [
        "第二段累计转角  (°)",
        "第二段机身 z 轴角速度  (rad/s)",
        "两段均按角度规划  /  第二段停稳角差  (°)",
        "144 对仿真  /  全周期左后轮法向峰值  (N)",
    ],
):
    ax.set_title(txt, loc="left", pad=12, color=ink, fontsize=12, weight="bold")
for idx, (mode, label, color) in enumerate(
    [
        ("joined", "原版 1 秒", red),
        ("timed", "限速 1 秒", blue),
        ("both", "两段按角度规划", teal),
    ]
):
    z = np.load(data / "cases" / f"{mode}_0.9_-1.3_150_50.npz")
    i = int(z["start"])
    t = np.arange(len(z["yaw"]) - i) * 0.02
    y = np.degrees(np.unwrap(z["yaw"][i:]) - z["yaw"][i])
    a.plot(t, y, c=color, lw=2.2, label=label)
    a.text(
        2.55,
        y[-1] + 1.7,
        f"{np.median(y[-25:]):.2f}°",
        color=color,
        fontsize=10,
        weight="bold",
    )
    v = z["body"][40 * i :, 5]
    b.plot((np.arange(len(v)) + 1) * 0.0005, v, c=color, lw=1.4)
for ax in a, b:
    ax.set(xlim=(0, 3.2), xlabel="时间 (s)")
    ax.axvline(1, c="#7e8b96", lw=1, ls=":")
a.set(ylim=(-15, 89), yticks=[0, 20, 40, 60, 80])
a.axhline(np.degrees(1.3), color=muted, lw=0.9, ls="--", zorder=0)
a.text(0.04, 77, "目标 74.48°", fontsize=9, color=muted)
b.set(ylim=(-1.55, 2.12), yticks=[-1.3, 0, 1.3])
for lim in (1.3, -1.3):
    b.axhline(lim, color=muted, ls="--", lw=1)
b.text(2.12, 1.45, "上限 1.3", fontsize=9, color=muted)
fig.legend(
    *a.get_legend_handles_labels(),
    ncol=3,
    frameon=False,
    fontsize=10,
    loc="center",
    bbox_to_anchor=(0.723, 0.857),
)


def load(name):
    with (data / name / "scores.csv").open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["m"] == "50"]


old, new = map(load, ("base", "waypoints"))
for k, col in [(1, blue), (-1, teal)]:
    rows = [r for r in new if float(r["r"]) * k < 0]
    c.scatter(
        [float(r["active_s"]) for r in rows],
        [float(r["error"]) for r in rows],
        c=col,
        alpha=0.75,
        edgecolors="white",
        linewidths=0.35,
        s=26,
        label="左转" if k == 1 else "右转",
    )
c.set(xlim=(1.77, 2.62), ylim=(-2.2, 2.2), xlabel="第二段主动时长 (s)")
for v in [-2, 2]:
    c.axhline(v, color=muted, lw=0.9, ls="--")
c.legend(frameon=False, ncol=2, fontsize=9, loc="lower left")
a0, a1 = [np.sort([float(r["cycle_rl_n"]) for r in rows]) for rows in [old, new]]
for v, col, lab in [(a0, red, "原版"), (a1, teal, "按角度规划")]:
    d.plot(np.arange(1, len(v) + 1), v, color=col, lw=2)
    d.text(79, v[-1] - 6, lab + "  " + str(int(round(max(v)))), fontsize=9, color=col)
d.set(xlabel="各自按峰值从低到高排序", xticks=[1, 36, 72, 108, 144], ylim=(780, 1320))
fig.text(
    0.077,
    0.025,
    "下排覆盖三档摩擦、双向、24 个首段目标。全周期从首段开转算至第二段静立尾窗结束，143/144 对左后轮峰值下降。",
    fontsize=10,
    color=muted,
)
fig.savefig(here / "限速换向.png")
