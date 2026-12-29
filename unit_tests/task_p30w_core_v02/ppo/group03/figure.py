"""Render local evidence in the background with /usr/bin/python3, no simulation."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
INK = "#132d44"
BLUE = "#255ca7"
TEAL = "#007969"
RED = "#bd4b25"
GREY = "#536c7e"
GRID = "#dbe4eb"
BG = "#f4f8fa"
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 12,
        "axes.edgecolor": GRID,
        "axes.labelcolor": GREY,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.unicode_minus": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
    }
)


def load(k):
    return json.loads((ROOT / (k + ".json")).read_text())


def panel(fig, x, y, title, sub):
    fig.text(x, y, title, weight="bold", fontsize=16)
    fig.text(x, y - 0.029, sub, color=GREY, fontsize=11.5)
    ax = fig.add_axes([x + 0.041, y - 0.291, 0.364, 0.230], facecolor=BG)
    for b in ax.spines.values():
        b.set_visible(False)
    ax.set_axisbelow(True)
    return ax


def render():
    d = load("comparison")
    a = load("audit")
    obj = load("objective")
    temp = load("temporal")
    fig = plt.figure(figsize=(15, 10.3), facecolor=BG)
    fig.text(
        0.05,
        0.944,
        "P30W    /    ROBOMOTION CORE     •     V0.2     /     MUJOCO     /     G03",
        size=11,
        color=BLUE,
        weight="bold",
    )
    fig.text(
        0.05,
        0.884,
        "第 48 次更新前停训，偏航跟踪未优于解析基线",
        size=24,
        weight="bold",
    )
    fig.text(
        0.05,
        0.843,
        "主比较固定第 36 步    ·    8 条开发回归    ·    前速 0.1–0.4 m/s    ·    转速 ±0.18 rad/s    ·    单一种子",
        color=GREY,
        size=13,
    )
    ax = panel(
        fig,
        0.05,
        0.762,
        "01    小批样本 KL 越过 0.03",
        "横轴为拟执行的更新序号。空心点对应被拒绝的一步。",
    )
    ax.grid(axis="y", color=GRID)
    for mid in (18.5, 36.5):
        ax.axvline(mid, color=GRID, ls="--")
    for key, color, name in [
        ("analytic_kl", TEAL, "解析 KL"),
        ("sample_kl", BLUE, "样本 KL"),
    ]:
        ax.plot(
            [s["step"] for s in a["rates"]],
            [s[key] for s in a["rates"]],
            lw=2,
            color=color,
            label=name,
        )
        ax.scatter(
            [48],
            [a["rejected"][key]],
            s=54,
            edgecolor=RED if key == "sample_kl" else color,
            facecolor=BG,
            lw=2,
            zorder=5,
        )
    ax.axhline(0.03, ls="--", color=RED, lw=1.5)
    ax.text(
        46.7,
        0.0337,
        f"{a['rejected']['sample_kl']:.6f}",
        color=RED,
        va="center",
        ha="right",
        size=11,
        weight="bold",
    )
    ax.set(
        xlim=(1, 49.5),
        ylim=(-0.0005, 0.0375),
        xticks=[1, 9, 18, 27, 36, 42, 48],
        yticks=[0, 0.01, 0.02, 0.03],
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.01, 1.03),
        frameon=False,
        fontsize=11,
        ncol=2,
        handlelength=1.5,
    )
    ax = panel(
        fig,
        0.529,
        0.762,
        "02    偏航误差只有 1 条低于解析基线",
        "G03 减去解析基线的偏航角速度 RMSE，每单位为 0.0001 rad/s。",
    )
    ax.grid(axis="y", color=GRID)
    comp = d["arc_regression"]["all"]["g03_vs_analytic"]["per_command"]
    pos = np.arange(4)
    ax.axhline(0, color=GREY, lw=1)
    for j, c, name in [(0, BLUE, "左转"), (1, TEAL, "右转")]:
        vs = [r["wz_rmse_rad_s"] * 1e4 for r in comp[j::2]]
        xx = pos + (j - 0.5) * 0.35
        ax.bar(xx, vs, color=c, width=0.31, label=name)
        for x, y in zip(xx, vs):
            ax.text(
                x,
                y + (0.11 if y > 0 else -0.13),
                f"{y:+.2f}",
                fontsize=10,
                ha="center",
                va="bottom" if y > 0 else "top",
                color=c,
            )
    ax.set(
        ylim=(-1.4, 3.4),
        yticks=[-1, 0, 1, 2, 3],
        xticks=pos,
        xticklabels=["0.1 m/s", "0.2 m/s", "0.3 m/s", "0.4 m/s"],
    )
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=11)
    ax = panel(
        fig,
        0.05,
        0.382,
        "03    综合代价下降，偏航代价上升",
        "每条 3 秒动作的代价分项取均值，显示 G03 相对解析基线的变化。",
    )
    ax.grid(axis="x", color=GRID)
    uv = obj["arc8"]
    keys = ["lateral", "forward", "yaw"]
    vs = [uv["g03"]["mean_cost"][k] - uv["analytic"]["mean_cost"][k] for k in keys]
    ax.axvline(0, color=GREY, lw=1)
    ax.barh([2, 1, 0], vs, color=[TEAL if v < 0 else RED for v in vs], height=0.48)
    for y, v in zip([2, 1, 0], vs):
        ax.text(
            v + (0.002 if v > 0 else -0.002),
            y,
            f"{v:+.5f}",
            va="center",
            ha="left" if v > 0 else "right",
            fontsize=11,
            color=TEAL if v < 0 else RED,
        )
    ax.set(
        xlim=(-0.091, 0.039),
        xticks=[-0.08, -0.06, -0.04, -0.02, 0, 0.02],
        yticks=[0, 1, 2],
        yticklabels=["偏航", "前向", "横向"],
        ylim=(-0.65, 2.65),
    )
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax = panel(
        fig,
        0.529,
        0.382,
        "04    9.5 Hz 有助于预测旧仿真里的波动",
        "40 条旧解析转弯，前 3 秒拟合，后 2 秒预测误差 RMSE，单位 rad/s。",
    )
    ax.grid(axis="y", color=GRID)
    groups = [
        temp["historical"][f"{speed}_{w}"]["body"]["test_rmse"]
        for speed in ("low", "high")
        for w in (0.18, 0.36)
    ]
    for j, row in enumerate(groups):
        ax.plot([j, j], [row["first3"], row["first3_fifth"]], lw=3, color="#a5b8c6")
    for key, c, label in [
        ("first3", BLUE, "原 1–3 倍频"),
        ("first3_fifth", TEAL, "再加 9.5 Hz"),
    ]:
        ax.scatter(pos, [r[key] for r in groups], s=100, color=c, label=label, zorder=4)
    ax.set(
        ylim=(0.030, 0.096),
        xlim=(-0.45, 3.45),
        yticks=[0.03, 0.05, 0.07, 0.09],
        xticks=pos,
        xticklabels=["低速 ±0.18", "低速 ±0.36", "高速 ±0.18", "高速 ±0.36"],
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        frameon=False,
        fontsize=11,
        ncol=2,
    )
    fig.add_artist(Line2D([0.05, 0.95], [0.038, 0.038], color=GRID, lw=1))
    fig.text(
        0.05,
        0.012,
        "低速为 0.1–0.4 m/s，高速为 0.5–1.0 m/s。图 04 仅为旧仿真信号的离线预测，未经闭环控制或实机验证。",
        size=11,
        color=GREY,
    )
    with (ROOT / "G03复核.png").open("wb") as f:
        fig.savefig(f, format="png", dpi=165)
    plt.close(fig)


def heatmap():
    import matplotlib.colors as colors

    traces = load("cadence")["windows"]
    fig = plt.figure(figsize=(13.5, 10.4), facecolor=BG)
    fig.text(
        0.055,
        0.951,
        "P30W    /    REAL & SIM      •      D04–D07     /     2026-12-12",
        size=11,
        color=BLUE,
        weight="bold",
    )
    fig.text(
        0.055, 0.89, "自主仿真的最大轮速误差，四段都在左后轮", size=23, weight="bold"
    )
    fig.text(
        0.055,
        0.851,
        "同场实测作参照    ·    每段各去掉首尾 1 秒    ·    使用 50 Hz 板端时间格点    ·    两组颜色分别按各自单位比较",
        size=12,
        color=GREY,
    )
    for offset, label in [(0.324, "原厂仿真存档"), (0.715, "自主 V0.2 解析控制器")]:
        fig.text(offset, 0.794, label, size=15, ha="center", weight="bold")
    legs = [
        "左前髋",
        "右前髋",
        "左后髋",
        "右后髋",
        "左前大腿",
        "右前大腿",
        "左后大腿",
        "右后大腿",
        "左前小腿",
        "右前小腿",
        "左后小腿",
        "右后小腿",
    ]
    wheels = ["左前轮", "右前轮", "左后轮", "右后轮"]
    for y, h, ix, labels, color, title, fmt in [
        (0.333, 0.387, slice(12), legs, BLUE, "腿位 · rad", ".3f"),
        (0.114, 0.129, slice(12, 16), wheels, "#944412", "轮速 · rad/s", ".3f"),
    ]:
        values = np.column_stack(
            [
                a["aligned50"][key]["per_axis"][ix]
                for key in ("factory", "analytic")
                for a in traces
            ]
        )
        m = values.max()
        cmap = colors.LinearSegmentedColormap.from_list(title, ["#ffffff", color])
        fig.text(0.056, y + h + 0.014, title, color=color, size=11, weight="bold")
        for j in range(2):
            ax = fig.add_axes([0.144 + 0.391 * j, y, 0.36, h])
            block = values[:, 4 * j : 4 * j + 4]
            ax.imshow(block, aspect="auto", cmap=cmap, vmin=0, vmax=m)
            for r in range(len(labels)):
                for c in range(4):
                    val = block[r, c]
                    ax.text(
                        c,
                        r,
                        format(val, fmt),
                        ha="center",
                        va="center",
                        color="white" if val / m > 0.67 else INK,
                        size=11.4,
                        weight="bold" if val == block[:, c].max() else "normal",
                    )
            ax.xaxis.tick_top()
            ax.set_xticks(
                range(4), ["D04 左", "D05 右", "D06 左", "D07 右"], fontsize=11
            )
            ax.set_yticks(
                range(len(labels)),
                labels if j == 0 else [""] * len(labels),
                fontsize=11.5,
            )
            ax.set_xticks(np.arange(-0.5, 4), minor=True)
            ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
            ax.grid(which="minor", color=BG, linewidth=2)
            ax.tick_params(which="minor", length=0)
            for b in ax.spines.values():
                b.set_visible(False)
    fig.text(
        0.055,
        0.058,
        "数字为逐轴 RMSE，颜色越深误差越大，粗体标出各列同类最大值。两套控制器的 MIT 目标和初态不同。",
        size=11.5,
        color=INK,
    )
    fig.text(
        0.055,
        0.028,
        "此图使用历史闭环仿真和原厂实机数据。图中不含 G03 权重在实机上的测试，也不能据此定位故障电机。",
        size=11,
        color=GREY,
    )
    with (ROOT / "D04-D07逐轴.png").open("wb") as f:
        fig.savefig(f, format="png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    render()
    heatmap()
