"""Draw common-event response delay errors from the complete two-cohort report."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


def draw(root):
    with (root / "逐轴结果.csv").open() as f:
        rows = list(csv.DictReader(f))
    modes = ("baseline", "hip_fixed", "fine")
    cohorts = ("original", "new")
    views = {c: {r["joint"]: r for r in rows if r["cohort"] == c} for c in cohorts}
    names = [f"{leg}_{part}_joint" for leg in ("FL", "RL", "FR", "RR")
             for part in ("hip", "thigh", "calf", "foot")]
    if len(rows) != 32 or any(set(v) != set(names) for v in views.values()):
        raise ValueError("两场必须各有 16 个唯一关节")
    def matrix(view):
        return np.array([[float(view[n][m + "_mae_ms"]) if view[n][m + "_mae_ms"] else np.nan
                          for m in modes] for n in names])
    tables = [matrix(views[c]) for c in cohorts]
    font = next((font for font in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP")
                 if any(f.name == font for f in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams["font.family"] = font
    color = LinearSegmentedColormap.from_list("delay", ["#f4f8f7", "#b6d7d1", "#4e938b", "#194c53"])
    color.set_bad("#e5e5e5")
    norm = Normalize(0, max(1, np.nanmax(tables)))
    fig, axes = plt.subplots(1,2,figsize=(8.3,7.1),sharey=True)
    labels = [f"{leg}{part}" for leg in ("左前", "左后", "右前", "右后") for part in ("髋", "大腿", "小腿", "轮")]
    for ax, title, values in zip(axes, ("上次验证动作", "新验证动作"), tables):
        ax.imshow(values, cmap=color, norm=norm, aspect="auto")
        ax.set_title(title, loc="center", fontsize=13, pad=24, weight="bold")
        ax.set_xticks(range(3),["上次模型","固定髋阻尼","再细化至 1 ms"])
        ax.xaxis.tick_top()
        ax.set_yticks(range(16),labels)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.spines[:].set_visible(False)
        for y in (3.5,7.5,11.5):
            ax.axhline(y,color="#ffffff",linewidth=3)
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                text = (f"{v:.2f}".rstrip("0").rstrip(".") if np.isfinite(v) else "—")
                ax.text(j,i,text,ha="center",va="center",fontsize=10,
                        color="white" if np.isfinite(v) and norm(v)>.64 else "#183537")
    fig.text(.11,.946,"P30W 合成动作：逐轴响应延迟误差",fontsize=17,weight="bold",color="#163237")
    fig.text(.11,.905,"三种冻结模型在共同可测指令边沿上的平均绝对误差，单位 ms",fontsize=10,color="#3d565a")
    fig.text(.11,.043,"颜色越深表示误差越大。0 表示在本次 2 ms 反馈采样上越阈时刻一致。",fontsize=9,color="#3d565a")
    fig.subplots_adjust(top=.782,bottom=.089,left=.14,right=.98,wspace=.14)
    fig.savefig(root / "逐轴误差.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    draw(p.parse_args().root.resolve())
