"""Regenerate report figures offline from tabulated diagnostics."""

import numpy as np
from pathlib import Path
import plots as p
from plots import BLUE, RED, INK, MUTED, ax, page, done, rows, legend

HERE = Path(__file__).resolve().parent
p.OUT = HERE / "figures"
DATA = HERE / "result"
NAVY = "#4655a1"
OCHRE = "#b27516"
GRAY = "#8798a8"
TONE = "#e9f3f4"


def vals(s, key):
    return np.array([float(q[key]) for q in s])


def zero(z):
    z.axhline(0, color=MUTED, lw=0.8)


def braking():
    records = rows(DATA / "松杆逐拍.csv")
    ts = rows(DATA / "时间线.csv")
    f = page(
        "01     /     RELEASE",
        "左右转松杆后的误差不对称",
        "12 月 12 日同一场实录  ·  V0.3.7 连续回放  ·  每 20 ms 读取一次  ·  左正右负，角差为仿真增量减实机增量",
    )
    legend(
        f,
        [
            ("实机 IMU", INK, "-"),
            ("解析仿真", BLUE, "-"),
            ("实机四轮阻尼切到 5", OCHRE, ":"),
            ("整形指令归零", GRAY, "--"),
        ],
        0.821,
    )
    for i, (label, name) in enumerate(
        [
            ("D02", "短左转"),
            ("D04", "长左转"),
            ("D05", "长右转"),
            ("D06", "长左转"),
            ("D07", "长右转"),
        ]
    ):
        r = [q for q in records if q["event"] == label]
        k = next(q for q in ts if q["event"] == label)
        c = i % 3
        lower = i >= 3
        left = 0.065 + 0.308 * c
        z = ax(
            f,
            [left, 0.176 if lower else 0.507, 0.257, 0.206],
            label + "    " + name + ("  ·  主机不完整" if i >= 3 else ""),
        )
        kd = float(k["kd_grid_from_grid_ms"])
        z.axvspan(kd, 360, facecolor="#fcf3de", alpha=0.8)
        z.axvline(360, color=GRAY, ls="--", lw=1.4)
        z.axvline(kd, color=OCHRE, ls=":", lw=1.7)
        zero(z)
        t = vals(r, "ms")
        for col, color in [("actual_deg", INK), ("sim_deg", BLUE)]:
            z.plot(t, vals(r, col), color=color, lw=2.4)
            z.scatter([600], [float(r[-1][col])], color=color, s=15)
        z.set(
            xlim=(0, 620),
            ylim=(-22, 32),
            xticks=[0, 200, 400, 600],
            yticks=[-20, 0, 20],
        )
        z.text(
            0.055,
            0.08 if i in (0, 1, 3) else 0.79,
            "600 ms 角差  %+.2f°" % float(k["err_600_deg"]),
            transform=z.transAxes,
            fontsize=11,
            weight="bold",
            color=RED,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.6),
        )
        if lower:
            z.set_xlabel("整机回零后时间（ms）", fontsize=10)
        if c == 0:
            z.set_ylabel("累计转角（°）", fontsize=10)
    f.text(0.68, 0.395, "为什么要分段看", fontsize=14, weight="bold")
    for j, s in enumerate(
        [
            "D04 和 D06 在色带内的角差",
            "分别增加 4.33° 和 7.40°。",
            "",
            "整形归零后，两次角差均回落。",
            "短左转则从减速早期就少转。",
        ]
    ):
        f.text(0.68, 0.348 - 0.038 * j, s, color=MUTED, fontsize=11)
    done(
        f,
        "五段制动",
        "起点为网格首次读到整机零请求，最晚约比原始消息晚 20 ms。D02 的两条切换线重合。角度来自机载 IMU，无外部位姿真值。",
    )


def phase():
    f = page(
        "02     /     RESTART",
        "重启后的角差主要在第二次制动中放大",
        "同一仿真世界分支  ·  首段 ±1.30 rad/s  ·  第二段 150 拍直达请求  ·  等待时间为整形后零指令的连续长度",
    )
    d = rows(DATA / "重启差分.csv")
    with np.load(DATA / "restart.npz") as a:
        k = int(np.argmax(abs(vals(d, "observed_final_deg"))))
        y = a["deg"][k]
        names = list(a["order"])
        v = y[names.index("forget75")] - y[names.index("keep74")]
    z = ax(
        f, [0.075, 0.474, 0.53, 0.264], "原 6.75° 反例    两分支自重启起的累计转角差"
    )
    z.axvspan(3, 4.5, color=TONE)
    x = np.arange(len(v)) * 0.02
    zero(z)
    z.plot(x, v, color=BLUE, lw=2.5)
    z.set(xticks=[0, 1, 2, 3, 4], xlim=(0, 4.5), ylim=(-2, 8.8), ylabel="角度差（°）")
    z.axvline(3, color=RED, lw=1.35, ls="--")
    z.text(3.06, -1.35, "松杆", color=RED, fontsize=10)
    z.text(2.16, -1.45, "−0.37°", color=INK)
    z.text(3.64, 7.36, "+6.75°", color=BLUE, weight="bold")
    z.set_xlabel("第二次起转后（s）")
    f.text(0.66, 0.755, "92 对同口径复核", weight="bold", fontsize=14)
    f.text(0.66, 0.662, "87 / 92", weight="bold", fontsize=25, color=BLUE)
    f.text(0.66, 0.613, "松杆后产生的角差更大", fontsize=12)
    f.text(0.66, 0.552, "平均绝对差     松杆前   0.41°", color=MUTED)
    f.text(0.66, 0.508, "                         松杆后   3.23°", color=MUTED)
    f.text(0.66, 0.451, "两项有符号，绝对值不能直接相加。", fontsize=9.8, color=MUTED)
    v = ax(
        f,
        [0.075, 0.155, 0.84, 0.157],
        "只多等 20 ms 和只改变计时规则的区别    绝对转角差（°）",
    )
    cols = [
        "wait_if_clear_final_deg",
        "fixed_clock_wait_final_deg",
        "clear_at_74_final_deg",
    ]
    for i, k in enumerate(cols):
        t = abs(vals(d, k))
        v.scatter(
            np.arange(len(d)),
            t,
            s=15,
            alpha=0.82,
            color=[GRAY, OCHRE, BLUE][i],
            label=["两边均清空", "冻结时钟多等一拍", "同拍清空与保留"][i],
        )
    v.legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.18), ncol=3, fontsize=9, frameon=False
    )
    v.set(xlim=(-1, 92), ylim=(-0.2, 7.35), xticks=[11, 34, 57, 80], yticks=[0, 3, 6])
    v.set_xticklabels(["右转后换向", "右转后同向", "左转后换向", "左转后同向"])
    done(
        f,
        "重启与制动",
        "每组从左到右为首次转向 151–173 拍。上图为首段 151 拍的同向左转。75 拍清空相位、74 拍保留相位。仅为解析仿真。",
    )


def contact():
    f = page(
        "03     /     CONTACT",
        "高摩擦假设下，原始时钟分支在松杆前失稳",
        "同一 D07 右转请求  ·  从 D04 起固定摩擦条件  ·  同一摩擦条件下各分支从相同状态起转",
    )
    data = rows(DATA / "floor/持续转向逐拍.csv")
    series = [
        ("0.9_keep_full", "0.9 保留记忆", RED),
        ("0.9_clear_full", "0.9 清空记忆", OCHRE),
        ("0.9_guard_full", "0.9 清空并保留保护", BLUE),
        ("0.7_keep_full", "0.7 原始基准", INK),
    ]
    legend(f, [(a, b, "-") for _, a, b in series], 0.82)
    z = ax(f, [0.077, 0.48, 0.55, 0.239], "仿真倾角（°）")
    lower = ax(
        f, [0.077, 0.153, 0.55, 0.185], "μ = 0.9 原始分支    每控制拍内的限矩轴子步数"
    )
    for tag, label, col in reversed(series):
        rec = [j for j in data if j["id"] == "D07_" + tag]
        tm = vals(rec, "ms") / 1000
        z.plot(tm, vals(rec, "tilt_deg"), color=col, lw=1.8)
        if tag == series[0][0]:
            lower.bar(tm, vals(rec, "clips"), width=0.019, color=RED)
    for h in [z, lower]:
        h.axvline(1.58, ls=":", color=OCHRE)
        h.axvline(3.7595, ls=":", color=RED)
        h.axvline(5.42, ls="--", color=MUTED)
        h.set_xlim(0, 6.1)
    z.scatter(5.42, 50.60665, s=25, color=RED, zorder=10)
    z.text(0.15, 36, "左后轮目标触界", color=OCHRE)
    z.text(2.13, 36, "右前大腿限矩", color=RED)
    z.text(4.19, 51.8, "姿态保护", color=RED)
    z.set_ylim(0, 60)
    lower.set_xlabel("自 D07 起转（s）")
    f.text(
        0.675,
        0.721,
        "5.42 s",
        fontsize=24,
        weight="bold",
        color=RED,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.6),
    )
    for j, line in enumerate(
        [
            "拒绝下一拍指令，仿真到此结束。",
            "网格在 9.96 s 读到请求归零。",
            "",
            "相同起点，改变时钟和保护",
            "保留旧相位             2,133 轴子步",
            "仅清除旧相位              384 轴子步",
            "清除并保留保护                0 轴子步",
            "",
            "0.9 为压力条件，实机地面未知。",
            "本图没有真实滑移或接触力测量。",
        ]
    ):
        f.text(
            0.675,
            0.663 - 0.051 * j,
            line,
            fontsize=10.8,
            color=INK if j == 3 else MUTED,
            weight="bold" if j == 3 else "normal",
        )
    done(
        f,
        "高摩擦反例",
        "一个轴子步等于一个关节在一个 0.5 ms 物理子步的限矩记录。一个控制拍为 20 ms。触界指轮轴目标达到 ±15 rad/s。",
    )


def design():
    f = page(
        "04     /     G05 DESIGN",
        "中速停车都能完成，角差仍随接触条件变化",
        "纯解析仿真  ·  每种条件 200 条  ·  同指令配对  ·  指令为 ±0.36 rad/s  ·  未训练，未测实机",
    )
    d = rows(DATA / "plan/解析预检.csv")
    choices = [(0.5, "μ = 0.5", NAVY), (0.7, "μ = 0.7", BLUE), (0.9, "μ = 0.9", RED)]
    legend(f, [(n, c, "-") for _, n, c in choices], 0.818)
    for i, s in enumerate([0.36, -0.36]):
        z = ax(
            f,
            [0.075 + 0.472 * i, 0.451, 0.4, 0.267],
            ("左转" if s > 0 else "右转") + "    各次停车绝对角差（°）",
        )
        for mu, txt, col in choices:
            sel = sorted(
                (r for r in d if float(r["rate"]) == s and float(r["mu"]) == mu),
                key=lambda x: (
                    ["none", "same", "opposite"].index(x["history"]),
                    int(x["gap"]),
                    int(x["phase_index"]),
                ),
            )
            ang = abs(vals(sel, "error_deg"))
            for j in range(5):
                k = slice(j * 20, (j + 1) * 20)
                z.plot(np.arange(100)[k], ang[k], color=col, lw=1.5, marker="o", ms=2.4)
        z.set(ylim=(0, 5.0), xlim=(-2, 101), xticks=[9.5 + 20 * i for i in range(5)])
        z.set_xticklabels(["首次", "同向 74", "同向 75", "反向 74", "反向 75"])
        for j in (1, 2, 3, 4):
            z.axvline(j * 20 - 0.5, color="#dce7ec")
    title = [
        "摩擦假设",
        "平均绝对角差",
        "最差角差",
        "最差相邻重启差",
        "限矩轴子步",
        "完成",
    ]
    xs = [0.077, 0.22, 0.399, 0.54, 0.734, 0.879]
    b = [r for r in rows(DATA / "plan/预检分组.csv") if r["rate"] == "0"]
    for x, t in zip(xs, title):
        f.text(x, 0.336, t, weight="bold", fontsize=11)
    for j, row in enumerate(sorted(b, key=lambda x: float(x["mu"]))):
        scores = [
            row["mu"],
            *[
                "%.2f°" % float(row[k])
                for k in ("mae_deg", "worst_deg", "pair_max_deg")
            ],
            row["clips"],
            row["completed"] + " / 200",
        ]
        for x, t in zip(xs, scores):
            f.text(x, 0.276 - 0.065 * j, t, fontsize=12, color=choices[j][2])
    done(
        f,
        "中速解析预检",
        "每组按 20 个松杆时刻排列。74、75 指整形后等待拍数。目标角为剩余整形角速度的积分，误差为仿真末角与该目标的差。",
    )


def boundary():
    f = page(
        "05     /     REPRESENTATION",
        "同一档位跨过制动阈值，停车角最多改变 3.25°",
        "V0.3.7  ·  原始中速档 0.36 rad/s  ·  每个摩擦假设 200 条  ·  角差为各数值版本与原双精度版本的仿真差",
    )
    data = rows(DATA / "precision/制动阈值.csv")
    z = ax(f, [0.078, 0.435, 0.48, 0.287], "只抬高最后一拍    停车角绝对变化（°）")
    cols = [("0.5", NAVY), ("0.7", BLUE), ("0.9", RED)]
    for mu, color in cols:
        a = np.sort(
            np.abs(
                vals(
                    [x for x in data if x["encoding"] == "last_up" and x["mu"] == mu],
                    "delta_deg",
                )
            )
        )
        z.plot(np.arange(1, 201), a, c=color, lw=2, label="μ = " + mu)
    z.set(
        xticks=[1, 50, 100, 150, 200],
        xlim=(0, 200),
        ylim=(-0.08, 3.55),
        yticks=[0, 1, 2, 3],
    )
    z.set_xlabel("每种条件内部由小到大排序", labelpad=7)
    z.legend(frameon=False, loc="upper left", fontsize=10)
    f.text(0.62, 0.743, "同状态，只改末个平顶拍", fontsize=13, weight="bold")
    f.text(0.62, 0.683, "0.36   →   0.36000000000000004", fontsize=12, color=MUTED)
    f.text(0.62, 0.607, "600 / 600", weight="bold", fontsize=24, color=BLUE)
    f.text(0.62, 0.559, "首个减速拍的 269 维观察完全相同", fontsize=11)
    f.text(0.62, 0.493, "200 / 600", weight="bold", fontsize=20, color=RED)
    f.text(0.62, 0.446, "停车角改变超过 1°", fontsize=11)
    cols = [0.078, 0.435, 0.60, 0.80]
    for x, name in zip(
        cols, ["与原双精度指令的差别", "锁存制动次数", "平均绝对变化", "最大绝对变化"]
    ):
        f.text(x, 0.292, name, weight="bold", fontsize=11)
    for i, (key, title) in enumerate(
        [
            ("last_down", "末拍调到相邻较小值"),
            ("last_up", "末拍调到相邻较大值"),
            ("float32", "全段单精度往返"),
        ]
    ):
        block = [x for x in data if x["encoding"] == key]
        d = np.abs(vals(block, "delta_deg"))
        color = [MUTED, BLUE, RED][i]

        def fmt(x):
            return f"{x:.2f}°" if x >= 0.005 else "< 0.001°"

        for x, value in zip(
            cols,
            [
                title,
                str((vals(block, "anchor") > 0).sum()),
                fmt(d.mean()),
                fmt(d.max()),
            ],
        ):
            f.text(x, 0.238 - 0.058 * i, value, fontsize=11, color=color)
    done(
        f,
        "速度表示边界",
        "三组分别与同一组 600 个参考配对。单精度整段往返会改变早期轨迹，只有末拍干预固定了此前的全部物理状态。",
    )


if __name__ == "__main__":
    p.OUT.mkdir(exist_ok=True)
    braking()
    phase()
    contact()
    design()
    boundary()
