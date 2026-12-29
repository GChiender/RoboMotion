"""Render local development-set comparison from pinned pre-step series."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b0b9c4",
        "text.color": "#183243",
        "axes.labelcolor": "#183243",
        "xtick.color": "#395767",
        "ytick.color": "#395767",
    }
)
here = Path(__file__).resolve().parent
source = here.parent / "task_p30w_core_v01/real/v01"
final = here / "final"
rows = json.loads((final / "replay.json").read_text())
fig = plt.figure(figsize=(12, 7.5), facecolor="white")
fig.text(0.066, 0.937, "P30W   /   连续转向与横移", fontsize=20, weight="bold")
fig.text(
    0.066,
    0.893,
    "同一实录指令与初态 · 模拟反馈闭环 · 角速度取每 20 ms 积分前样本",
    color="#59717e",
)
gs = fig.add_gridspec(
    2, 2, top=0.785, bottom=0.14, left=0.08, right=0.96, hspace=0.59, wspace=0.25
)
colors = ["#425966", "#d68451", "#008474"]
for j, (pair, label) in enumerate([("first", "D04-D05"), ("second", "D06-D07")]):
    with np.load(source / (pair + ".npz")) as a, np.load(final / (label + ".npz")) as b:
        ax = fig.add_subplot(gs[0, j])
        t = (a["board_ns"] - a["edges_ns"][0, 0]) * 1e-9
        for y, color, title, lw in zip(
            [a["imu"][:, 5], a["observed_sim"][:, 9], b["velocity"][:, 5]],
            colors,
            ["实测 IMU", "V0.1", "V0.2"],
            [1.15, 1.4, 1.65],
        ):
            ax.plot(t, y, color=color, lw=lw, label=title)
        ax.set(
            xlim=(t[0], t[-1]), ylim=(-2.5, 2.5), xlabel="相对首次动作指令的时间（s）"
        )
        ax.set_title(label + "    偏航角速度（rad/s）", loc="left", weight="bold")
        if not j:
            handles, labels = ax.get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper right",
    bbox_to_anchor=(0.975, 0.962),
    ncol=3,
    frameon=False,
)
ax = fig.add_subplot(gs[1, 0])
a = dict(np.load(source / "first.npz"))
b = dict(np.load(final / "D04-D05.npz"))
t = (a["board_ns"] - a["edges_ns"][1, 0]) * 1e-9
for y, c in zip([a["imu"][:, 5], a["observed_sim"][:, 9], b["velocity"][:, 5]], colors):
    ax.plot(t, y, color=c, lw=1.6)
ax.set(xlim=(2, 6), ylim=(-2.25, -0.3), xlabel="相对 D05 指令的时间（s）")
ax.set_title("D05    右转稳段放大（rad/s）", loc="left", weight="bold")
ax = fig.add_subplot(gs[1, 1])
x = np.arange(5)
for k, dx, c in [("v01", -0.18, colors[1]), ("v02", 0.18, colors[2])]:
    y = [rows[f"B0{i}"][k]["sim_dx_m"] * 1000 for i in range(1, 6)]
    b = ax.bar(x + dx, y, 0.33, color=c)
    ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
ax.axhline(0, color="#9db2bb", lw=0.8)
ax.set_xticks(x, ["B01 左", "B02 左", "B03 右", "B04 左", "B05 右"])
ax.set(ylim=(-31, 34), xlabel="正值为前偏，负值为后偏")
ax.set_title("五段横移    仿真纵向净偏移（mm）", loc="left", weight="bold")
for ax in fig.axes:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e9ed", lw=0.8)
    ax.tick_params(length=0, pad=5)
fig.text(
    0.066,
    0.033,
    "开发数据    /    横移采用实录速度请求，位移由仿真计算。外部定位真值及独立留出验证均缺失。",
    fontsize=10,
    color="#59717e",
)
fig.savefig(here / "转向与横移.png", dpi=140)
