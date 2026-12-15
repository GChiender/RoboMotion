"""Plot the input delay recovery and paired held-out response errors on a common ms scale."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager


def draw(folder):
    folder = Path(folder)
    truth = json.loads((folder / "fixtures/truth.json").read_text())["changed_axes"]
    profile = json.loads((folder / "验证/profile.json").read_text())
    with (folder / "验证/per_joint.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    names = [row["joint"] for row in rows]
    if set(names) != set(truth) or len(rows) != 16:
        raise ValueError("Expected the 16 unique declared and observed axes")

    for family in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP"):
        if any(f.name == family for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = [family, "DejaVu Sans"]
            break
    leg = {"FL": "左前", "RL": "左后", "FR": "右前", "RR": "右后"}
    part = {"hip": "髋", "thigh": "大腿", "calf": "小腿", "foot": "轮"}
    labels = [f"{leg[n.split('_')[0]]} · {part[n.split('_')[1]]}" for n in names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.7, 6.8), sharey=True)
    blue, orange, ink = "#127369", "#BA582B", "#354660"
    for ax in (ax1, ax2):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DBE2E5", linewidth=0.65)
        for n in (3.5, 7.5, 11.5):
            ax.axhline(n, color="#C8D1D7", lw=0.9)
        ax.tick_params(length=0, pad=5, labelsize=10, colors="#243544")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B1C1C8")
        ax.set_xlabel("毫秒")
    ax1.set_yticks(range(16), labels)
    ax1.set_ylim(15.6, -0.8)
    maximum = 0
    for i, row in enumerate(rows):
        name = row["joint"]
        y1, y2 = i - .13, i + .13
        inj = truth[name]["delay_ms"]
        fitted = profile["parameters"][name]["delay_ms"]
        maximum = max(maximum, inj, fitted)
        ax1.plot([inj, fitted], [y1, y2], color="#B3BFC4", lw=1)
        ax1.scatter(inj, y1, s=30, marker="o", color=ink, label="设定值" if i == 0 else None)
        ax1.scatter(fitted, y2, s=28, marker="D", color=blue, label="冻结模型" if i == 0 else None)
        vals = [row[m+"_paired_delay_mae_ms"] for m in ("factory", "calibrated")]
        if not all(vals):
            ax2.text(.5, i, "缺少配对", color="#727D82", va="center", fontsize=8)
            continue
        before, after = map(float, vals)
        maximum = max(maximum, before, after)
        ax2.plot([before, after], [y1,y2], color="#B3BFC4", lw=1)
        ax2.scatter(before, y1, s=30, marker="o", color=orange)
        ax2.scatter(after, y2, s=28, marker="D", color=blue)
    ax2.scatter([], [], s=30, marker="o", color=orange, label="原厂模型")
    ax2.scatter([], [], s=28, marker="D", color=blue, label="冻结模型")
    for ax, title in [(ax1, "有效输入延时"), (ax2, "响应延迟的平均绝对误差")]:
        ax.set_title(title, loc="left", pad=35, fontsize=13, fontweight="bold")
        ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=2, fontsize=9, frameon=False,
                  handletextpad=.3, columnspacing=1.2)
        ax.set_xlim(-1.4, max(5, maximum) + 2)
    fig.text(.09, .95, "P30W  ·  16 轴合成动作留出验证", fontsize=19, fontweight="bold", color="#1E3241")
    fig.text(.09, .032, "左图为注入参数与拟合参数。右图只统计同一起点、同一响应通道的可比样本。", fontsize=9, color="#445665")
    fig.subplots_adjust(top=.82, bottom=.13, left=.13, right=.98, wspace=.15)
    fig.savefig(folder / "逐轴延迟.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    draw(parser.parse_args().root.resolve())
