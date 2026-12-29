"""Draw the measured comparison from the frozen CSV and trajectory arrays."""

import csv
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
DATA = HERE / "release"
PPO = HERE / "g04/comparison"
OUT = HERE / "figures"
BLUE = "#167B89"
INK = "#142940"
MUTED = "#54687b"
GRAY = "#8c9bb0"
OLD = "#8292a6"
RED = "#bc4d20"
LIGHT = "#f0f5f7"
YELLOW = "#fbead7"
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": "#d6e0e7",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.unicode_minus": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlecolor": INK,
        "lines.solid_capstyle": "round",
    }
)


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def page(code, title, sub):
    f = plt.figure(figsize=(13, 8.5), dpi=135, facecolor="white")
    f.text(
        0.058,
        0.951,
        "ROBOMOTION    /    P30W     •     " + code,
        fontsize=10,
        color=BLUE,
        weight="bold",
    )
    f.text(0.057, 0.89, title, fontsize=23, weight="bold")
    f.text(0.058, 0.85, sub, fontsize=11, color=MUTED)
    return f


def legend(f, items, y=0.79):
    handles = [
        Line2D([0], [0], color=c, lw=2.7, linestyle=st, label=name)
        for name, c, st in items
    ]
    f.legend(
        handles=handles,
        loc="upper left",
        ncol=len(items),
        frameon=False,
        bbox_to_anchor=(0.049, y),
        fontsize=11.5,
        columnspacing=2.4,
    )


def ax(f, loc, lbl):
    z = f.add_axes(loc)
    z.set_axisbelow(True)
    z.grid(axis="y", color="#e4ecf0", lw=0.8)
    z.set_title(lbl, loc="left", fontsize=13, weight="bold", pad=11)
    z.tick_params(pad=6, labelsize=10)
    return z


def done(f, name, line):
    f.add_artist(
        Line2D(
            [0.058, 0.954],
            [0.066, 0.066],
            color="#dce7ec",
            lw=1,
            transform=f.transFigure,
        )
    )
    f.text(0.058, 0.027, line, color=MUTED, fontsize=10)
    f.savefig(OUT / (name + ".png"), facecolor="white")
    plt.close(f)


def summary(data):
    f = page(
        "01     高速原地转向",
        "四段转向的步频、相位与轮速误差都下降",
        "D04 和 D05 用于建模，D06 和 D07 来自同场复测。每段各去掉首尾 1 秒，按原来的板端时钟计算。",
    )
    f.legend(
        handles=[
            Patch(color=OLD, label="V0.2 解析基线"),
            Patch(color=BLUE, label="V0.3.5 解析候选"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.049, 0.827),
        ncol=2,
        frameon=False,
    )
    metrics = [
        ("hz_diff", "腿位主频绝对误差  /  Hz", 0.32, 3),
        ("relative_deg", "12 条腿轴的相对相位误差  /  °", 58, 1),
        ("wheel", "4 轮速度反馈 RMSE  /  rad/s", 3.6, 2),
        ("leg", "12 条腿轴位置 RMSE  /  rad", 0.12, 3),
    ]
    labels = ["D04  左", "D05  右", "D06  左", "D07  右"]
    for j, (key, title, top, dec) in enumerate(metrics):
        a = ax(
            f, [0.084 + 0.465 * (j % 2), 0.512 - 0.365 * (j // 2), 0.394, 0.2], title
        )
        a.axvspan(1.5, 3.5, color=LIGHT, zorder=-2)
        for tag, delta, color in [("v02", -0.18, OLD), ("v035", 0.18, BLUE)]:
            vs = [x[key] for x in data["windows"] if x["version"] == tag]
            bars = a.bar(np.arange(4) + delta, vs, width=0.32, color=color)
            for b, v in zip(bars, vs):
                text = f"{v:.{dec}f}" if v >= 0.001 else "<0.001"
                a.text(
                    b.get_x() + 0.16,
                    v + top * 0.025,
                    text,
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=BLUE if delta > 0 else MUTED,
                )
        a.set_xlim(-0.5, 3.5)
        a.set_ylim(0, top)
        a.set_xticks(range(4), labels)
    done(
        f,
        "四窗误差",
        "浅色底纹表示复测。相对相位是 66 对关节相位差的平均绝对误差。腿位主频并不直接计数足地接触。",
    )


def yaw():
    z = np.load(DATA / "yaw.npz")
    f = page(
        "02     松杆与停稳",
        "D06 松杆后的偏航偏差影响了接下来的右转",
        "D06、D07 连续运行，换向不重置世界。误差为仿真相对初值的偏航变化减去 IMU 偏航变化。",
    )
    legend(
        f,
        [
            ("V0.2", OLD, "--"),
            ("V0.3.1 训练时解析底座", RED, "-"),
            ("V0.3.5 含减速修正", BLUE, "-"),
        ],
        0.825,
    )
    a = ax(f, [0.085, 0.462, 0.865, 0.25], "同场第二对的偏航误差  /  °")
    edges = z["second_edges"]
    t = z["second_t"]
    for lo, hi in [(edges[0, 1], edges[1, 0]), (edges[1, 1], t[-1])]:
        a.axvspan(lo, hi, color=YELLOW, zorder=-1)
    a.axhline(0, color=INK, alpha=0.4, lw=0.9)
    for k, c, st in [("v02", OLD, "--"), ("v031", RED, "-"), ("v035", BLUE, "-")]:
        a.plot(t, z["second_" + k + "_yaw"] - z["second_degrees"], st, lw=1.8, color=c)
    for x, label in [
        (5, "D06   左转"),
        (11.04, "松杆"),
        (16.8, "D07   右转"),
        (22.52, "松杆"),
    ]:
        a.text(x, 14.9, label, ha="center", va="center", fontsize=10)
    a.set_ylim(-12, 16.5)
    a.set_xlim(0, t[-1])
    a.set_xticks(np.arange(0, 24, 2))
    a.set_xlabel("从这对记录起点开始的时间  /  s")
    x = rows(DATA / "制动消融.csv")
    for j, (key, lbl) in enumerate(
        [
            ("after_error", "松杆后新增的偏航误差  /  °"),
            ("wheel_fb", "松杆后的四轮反馈 RMSE  /  rad/s"),
        ]
    ):
        a = ax(f, [0.085 + j * 0.464, 0.138, 0.398, 0.164], lbl)
        a.axhline(0, color=INK, alpha=0.5, lw=0.8)
        for version, dx, c in [("ref", -0.175, RED), ("both", 0.175, BLUE)]:
            vals = [float(y[key]) for y in x if y["variant"] == version]
            a.bar(np.arange(4) + dx, vals, width=0.313, color=c)
            for i, v in enumerate(vals):
                a.text(
                    i + dx,
                    v,
                    f"{v:.2f}",
                    va="bottom" if v > 0 else "top",
                    fontsize=9,
                    ha="center",
                    color=c,
                )
        a.set_xticks(range(4), ["D04", "D05", "D06", "D07"])
        a.set_ylim((-8.8, 13) if not j else (0, 2.8))
    done(
        f,
        "偏航与制动",
        "松杆后统计到下一次起转或片段终点。D06 的偏差增量从 +10.16° 降到 +5.10°。候选仍有停稳角偏差。",
    )


def train():
    f = page(
        "03     G04   /   残差 PPO",
        "第 48 步更新前停止，保留解析控制器",
        "一组离线训练，种子 17。第 36 步是预定比较点。八条曲线固定在角速度 ±0.18 rad/s，前速为 0.1 至 0.4 m/s。",
    )
    legend(
        f,
        [
            ("小批样本 KL", BLUE, "-"),
            ("解析 KL", OLD, "--"),
            ("停止线 0.030", RED, "--"),
        ],
        0.824,
    )
    a = ax(f, [0.09, 0.464, 0.854, 0.25], "每次更新前的策略差异")
    hist = rows(PPO / "G04逐步更新.csv")
    steps = [int(r["step"]) for r in hist]
    for col, c, st in [("analytic_kl", OLD, "--"), ("sample_kl", BLUE, "-")]:
        a.plot(steps, [float(r[col]) for r in hist], st, color=c, lw=1.7)
    a.axhline(0.03, color=RED, lw=1, linestyle="--")
    a.axvline(36, color=INK, ls=":", lw=1)
    a.text(35.5, 0.035, "第 36 步", ha="right", fontsize=10)
    a.scatter([48], [float(hist[-1]["sample_kl"])], color=RED, s=35, zorder=4)
    a.text(47.55, 0.035, "0.03250  拒绝更新", color=RED, ha="right", fontsize=10)
    a.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48])
    a.set_xlim(0.6, 48.7)
    a.set_ylim(-0.001, 0.039)
    a.set_xlabel("拟执行的更新序号")
    a = ax(
        f,
        [0.09, 0.139, 0.854, 0.17],
        "第 36 步相对解析基线的偏航角速度 RMSE 变化  /  mrad/s",
    )
    r = read(PPO / "scores.json")["results"]["arc8"]["details"]
    for i, (before, after) in enumerate(
        zip(r["v031"]["per_command"], r["g04"]["per_command"])
    ):
        d = 1000 * (after["wz_rmse_rad_s"] - before["wz_rmse_rad_s"])
        c = BLUE if d < 0 else RED
        a.bar(i, d, width=0.46, color=c)
        a.text(
            i,
            d,
            f"{d:+.3f}",
            color=c,
            ha="center",
            va="top" if d < 0 else "bottom",
            fontsize=9,
        )
    a.axhline(0, color=INK, lw=0.8)
    a.set_ylim(-0.14, 0.21)
    a.set_xticks(
        range(8),
        [
            f"{v['command'][0]:.1f}  " + ("左" if v["command"][2] > 0 else "右")
            for v in r["g04"]["per_command"]
        ],
    )
    done(
        f,
        "G04更新与转向",
        "负值表示改善，正值表示变差。5 条改善、3 条变差。八条等权平均增加 0.0237 mrad/s，本组权重未启用。",
    )


def main():
    for p, fs in [
        (DATA, read(DATA / "index.json")["files"]),
        (PPO, read(PPO / "hashes.json")),
    ]:
        for k, v in fs.items():
            if hashlib.sha256((p / k).read_bytes()).hexdigest() != v:
                raise ValueError(k)
    OUT.mkdir(exist_ok=True)
    summary(read(DATA / "report.json"))
    yaw()
    train()


if __name__ == "__main__":
    main()
