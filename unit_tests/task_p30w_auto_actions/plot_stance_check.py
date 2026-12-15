"""Draw 002's independent holdout response before and after the turn reference."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)
    with np.load(args.series, allow_pickle=False) as curves:
        for key, label, color, style in (("factory", "原厂基准", "#ab540e", "--"),
                                         ("candidate", "增加关节干摩擦", "#246aa5", "-"),
                                         ("real", "实机 IMU", "#163b39", "-")):
            if key + "_tilt" in curves:
                a.plot(curves["pre_t"], curves[key+"_tilt"], color=color, ls=style, label=label)
                b.plot(curves["post_t"], curves[key+"_yaw"], color=color, ls=style)
    b.axhspan(-61, -59, color="#1e7758", alpha=.10, zorder=-1)
    a.set(title="起转前的机身倾角", ylabel="相对竖直的倾角 (°)")
    b.set(title="相同 MIT 指令下的转角", ylabel="相对开场基准的航向 (°)")
    for axis in (a, b):
        axis.set_xlabel("相对开场 IMU 基准的时间 (s)")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=9, frameon=False, loc="upper left")
    fig.suptitle("右转 002 留出验证", fontsize=15)
    fig.savefig(args.output, dpi=160)
