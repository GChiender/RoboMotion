"""Render one action from the aligned URDF output with the system Matplotlib installation."""

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_curves(root, budget=4800):
    summary = json.loads((root / "summary.json").read_text())
    stride = max(1, int(np.ceil(summary["rows"] / budget)))
    with (root / "joint_metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    names = [r["joint"] for r in metrics]
    legs = [i for i, n in enumerate(names) if not n.endswith("_foot_joint")]
    wheels = [i for i, n in enumerate(names) if n.endswith("_foot_joint")]

    # Pick a representative channel by enabled rows and error magnitude. A thigh
    # joint and the FL wheel are sensible defaults when there is no active request.
    def choose(indices, mode, fallback, suffix):
        counts = [int(metrics[i][f"{mode}_valid_rows"]) for i in indices]
        ranked = [
            (counts[j], float(metrics[i][f"{mode}_rmse_{suffix}"] or 0), -i, i) for j, i in enumerate(indices)
        ]
        return max(ranked)[-1] if any(counts) else names.index(fallback)

    leg = choose(legs, "position", "FL_thigh_joint", "rad")
    wheel = choose(wheels, "velocity", "FL_foot_joint", "rad_s")
    chunks = []
    last_signature = None
    span_ids = np.zeros(9, dtype=np.int64)
    first_ns = None
    offset = 0
    for filename in sorted((root / "segments").glob("*.npz")):
        with np.load(filename, allow_pickle=False) as a:
            ts = a["mono_ns"]
            if first_ns is None:
                first_ns = int(ts[0])
            joint_ok = a["joint_observation_valid"]
            q = np.where(joint_ok, a["q"][:, leg], np.nan)
            dq = np.where(joint_ok, a["dq"][:, wheel], np.nan)
            active_position = np.isfinite(a["q_target_minus_feedback_rad"][:, leg])
            active_velocity = np.isfinite(a["dq_target_minus_feedback_rad_s"][:, wheel])
            target = a["target"]
            residual = np.linalg.norm(a["gravity_residual_m_s2"], axis=1)
            y = np.column_stack(
                [
                    q,
                    np.where(active_position, target[:, leg, 0], np.nan),
                    dq,
                    np.where(active_velocity, target[:, wheel, 1], np.nan),
                    a["wheel_fk_base_m"][:, :, 2],
                    residual,
                ]
            )
            # Assign a new curve span at every full-resolution validity or run
            # transition, including transitions that fall between plotted rows.
            signature = np.column_stack((a["sequence_id"], np.isfinite(y)))
            prev = signature[:1] if last_signature is None else last_signature[None]
            old = np.vstack((prev, signature[:-1]))
            breaks = (signature[:, 0:1] != old[:, 0:1]) | (signature[:, 1:] != old[:, 1:])
            spans = span_ids + np.cumsum(breaks, axis=0)
            span_ids = spans[-1]
            last_signature = signature[-1]
            idx = np.arange((-offset) % stride, len(ts), stride, dtype=int)
            if offset + len(ts) == summary["rows"]:
                idx = np.unique(np.r_[idx, len(ts) - 1])
            if len(idx):
                chunks.append(((ts[idx] - first_ns) * 1e-9, y[idx], spans[idx]))
            offset += len(ts)
    t, y, spans = (np.concatenate([part[i] for part in chunks]) for i in range(3))
    return summary, t, y, spans, names[leg], names[wheel]


def draw(root):
    info, t, y, spans, leg, wheel = read_curves(root)
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True, layout="constrained")

    def line(ax, col, label, color):
        # Insert NaN separators without dropping actual valid endpoints. Markers
        # keep a one-sample span visible, including very short interrupted actions.
        cuts = np.flatnonzero(np.diff(spans[:, col]) != 0) + 1
        xplot = np.insert(t, cuts, np.nan)
        yplot = np.insert(y[:, col], cuts, np.nan)
        ax.plot(xplot, yplot, lw=1.1, color=color, label=label, marker=".", markersize=1.5)

    fig.suptitle(f"P30W 同段动作对照  ·  {info['rows']:,} 个反馈帧  ·  {info['sequences']} 段", fontsize=16)
    teal, orange = "#087F83", "#C86520"
    for ax, col, name, unit, threshold in (
        (axes[0], 0, leg, "关节角（rad）", "位置"),
        (axes[1], 2, wheel, "轮角速度（rad/s）", "速度"),
    ):
        line(ax, col, "实测反馈", teal)
        valid_targets = np.isfinite(y[:, col + 1]).any()
        if valid_targets:
            line(ax, col + 1, "启用增益的 MIT 目标", orange)
        else:
            ax.text(
                0.99,
                0.9,
                "图中取样点没有启用" + threshold + "增益的有效目标",
                ha="right",
                va="top",
                transform=ax.transAxes,
                color="#655044",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
            )
        ax.set_title(name, loc="left")
        ax.set_ylabel(unit)
        ax.legend(loc="upper left", fontsize=8)
    for i, (name, color) in enumerate(
        zip(("FL", "RL", "FR", "RR"), ("#007D77", "#B55128", "#6759A3", "#927800"))
    ):
        line(axes[2], 4 + i, name, color)
    axes[2].set_title("实测关节角驱动 URDF 正运动学", loc="left")
    axes[2].set_ylabel("基座系轮心 z（m）")
    axes[2].legend(loc="upper left", ncol=4, fontsize=8)
    line(axes[3], 8, "三轴向量差的模", teal)
    axes[3].set_title("实测比力减去按同帧 IMU 姿态投影的静态重力参考", loc="left")
    axes[3].set_ylabel("差值（m/s²）")
    if not np.isfinite(y[:, 8]).any():
        axes[3].text(0.5, 0.5, "图中取样点缺有效 IMU 或姿态", ha="center", transform=axes[3].transAxes)
    for ax in axes:
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(axis="y", alpha=0.18)
    axes[-1].set_xlabel("从本动作首个关节反馈起的工作站单调时间（秒）")
    temporary = root / "quicklook.tmp.png"
    fig.savefig(temporary, dpi=145, facecolor="white")
    plt.close(fig)
    temporary.replace(root / "quicklook.png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
