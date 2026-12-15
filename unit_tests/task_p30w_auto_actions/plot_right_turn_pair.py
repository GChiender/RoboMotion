"""Plot the two signed right-turn replays on their native IMU time axis."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_turn_tail import measure_settled_tail


def plot(session, curve_paths, output):
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.1), sharex="col", sharey="row", constrained_layout=True)
    for col, (suffix, curve_path) in enumerate(zip(("001", "002"), curve_paths)):
        trial = session / "自动补录" / f"原地右转60度_{suffix}"
        meta = json.loads((trial / "trial.json").read_text())
        tail = measure_settled_tail(trial, meta, -60)
        if tail["status"] != "observed":
            raise ValueError(f"{trial.name} 缺少可核验的停稳窗")
        zero_t = (tail["zero_echo_board_ns"] - tail["reference_board_ns"]) / 1e9
        with np.load(curve_path, allow_pickle=False) as a:
            t = a["time_from_reference_s"]
            np.testing.assert_allclose(t, (a["board_ns"] - tail["reference_board_ns"])/1e9, atol=1e-7)
            for row, (field, unit) in enumerate((("yaw_deg", "相对航向 (°)"), ("gyro_z_rad_s", "机体 Z 轴角速度 (rad/s)"))):
                ax = axes[row, col]
                for prefix, label, color, style, width in (
                    ("baseline", "原厂模型", "#bd5a14", "--", 1.5),
                    ("calibrated", "校准候选", "#216da4", "-", 1.5),
                    ("real", "实机 IMU", "#162f2b", "-", 1.3),
                ):
                    ax.plot(t, a[f"{prefix}_{field}"], label=label, color=color, ls=style, lw=width)
                ax.axvline(zero_t, ls=":", lw=1, color="#606670", label="板端回零")
                ax.grid(axis="y", alpha=.2)
                ax.spines[["right", "top"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(unit)
            axes[0, col].axhspan(-61, -59, color="#1d7858", alpha=.10, zorder=-1)
            axes[0, col].set_title(f"右转 {suffix}  ·  " + ("标定" if col == 0 else "留出验证"))
            axes[1, col].set_xlabel("相对开场 IMU 基准的时间 (s)")
    axes[0, 0].legend(loc="best", fontsize=8, frameon=False, ncol=2)
    fig.suptitle("P30W 两次右转的同指令仿真与实机对照", fontsize=15)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("curve_paths", type=Path, nargs=2, metavar="NPZ")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.session, args.curve_paths, args.output)
