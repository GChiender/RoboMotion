"""Render local simulation/telemetry evidence from verified tables. No live UI or media."""

import numpy as np
from figures import canvas, save, load, table, E, BLUE, AMBER, TEAL, INK, GREY


def replay(trace, freq):
    body = trace["body"]
    off = len(trace["yaw"]) - 500
    idx = np.arange(30, 40 * off, 10 if freq == 200 else 40) - 1
    # Prepend -5 ms and the correctly measured t=0 sample for the dense stream.
    if freq == 200:
        idx = np.arange(10, 40 * off, 10) - 1
    b = body[idx]
    w, x, y, z = b[:, 6:].T
    o = np.c_[
        b[:, 3:6], -2 * (x * z - w * y), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1
    ]
    o = np.vstack(
        [
            np.r_[trace["gyro"][0], trace["down"][0]],
            *([trace["boundary"]] if freq == 200 else []),
            o,
        ]
    )
    rate = -(o[:, 1] * o[:, 4] + o[:, 2] * o[:, 5]) / (o[:, 4] ** 2 + o[:, 5] ** 2)
    phi = np.r_[0, np.cumsum((rate[1:] + rate[:-1]) * 0.5 / freq)] + 0.005 * (
        rate - rate[0]
    )
    a = np.unwrap(trace["yaw"][: off + 1])
    return np.degrees(phi[:: freq // 50] - (a - a[0]))


def sensor():
    fig, (a, b, c, d) = canvas(
        "P30W    保留控制拍之间的 IMU，三圈转角估计偏差减小",
        "50 Hz 控制周期不变    /    A、B、C 为 MuJoCo    /    D 只比较同一机器狗实录的两种取样方式",
        2,
        2,
        9.3,
    )
    trace = load(E / "stand200/single_0.7_1080_1.npz")
    for f, col in [(50, AMBER), (200, TEAL)]:
        vals = replay(trace, f)
        a.plot(
            np.arange(len(vals)) * 0.02, vals, color=col, label=f"{f} Hz 积分", lw=1.8
        )
    a.axhline(0, color=GREY, lw=0.75)
    a.set(xlim=(0, 24), ylabel="积分角减机身真值  /  °", xlabel="从静止起转  /  s")
    a.legend(ncol=2, loc="upper left", fontsize=10)
    a.set_title("A    同一条左转 1,080° 轨迹，μ = 0.7", loc="left", pad=10)
    labels = []
    data = {}
    for group, hz, col in [("stand", 50, AMBER), ("stand200", 200, TEAL)]:
        t = table(E / group / "nominal.csv")
        cases = [
            r
            for r in t
            if r["part"] == "1" and r["pair"] == "0" and abs(float(r["target"])) == 1080
        ]
        data[hz] = cases
        v = [float(r["error_deg"]) for r in cases]
        labels = [r["mu"] + (" 右" if float(r["target"]) < 0 else " 左") for r in cases]
        b.bar(
            np.arange(6) + (-0.18 if hz == 50 else 0.18),
            v,
            width=0.34,
            color=col,
            label=str(hz) + " Hz",
        )
        turn = table(E / group / "nominal.csv")
        final = [
            r
            for r in turn
            if r["pair"] == "1"
            and r["mu"] == "0.7"
            and ((r["part"] == "1") == (r["target"] == "-1080"))
        ]
        assert len(final) == 2
        x = [float(u["error_deg"]) for u in final] + [float(final[-1]["net_deg"])]
        bars = c.bar(
            np.arange(3) + (-0.17 if hz == 50 else 0.17), x, width=0.32, color=col
        )
        c.bar_label(bars, fmt="%+.2f", padding=2, fontsize=10)
    for ax in [b, c]:
        ax.axhline(0, color=GREY, lw=0.8)
        for v in [-2, 2]:
            ax.axhline(v, color=GREY, lw=0.8, ls="--")
    b.set(
        xticks=np.arange(6),
        xticklabels=labels,
        ylim=(-2.65, 2.65),
        ylabel="归零 4 s 后角差  /  °",
        xlabel="摩擦系数与方向",
    )
    b.set_title("B    三圈单段，按两种取样分别闭环运行", loc="left", pad=10)
    c.set(
        xticks=np.arange(3),
        xticklabels=["右转三圈", "再左转三圈", "最终净角差"],
        ylabel="带符号误差  /  °",
        ylim=(-2.9, 2.9),
    )
    c.set_title("C    μ = 0.7，净角差会掩盖每一段的少转", loc="left", pad=10)
    t = table(E / "archived_imu/intervals.csv")
    for code, col in [("D04", BLUE), ("D05", TEAL)]:
        g = [
            r
            for r in t
            if r["tail_ms"] == "0"
            and r["name"] == code
            and r["strategy"].startswith("phase_")
        ]
        d.plot(
            np.arange(4),
            [float(r["vs_native"]) for r in g],
            marker="o",
            ls="-",
            color=col,
            label=code,
        )
    d.set(
        ylim=(-1.25, 1.25),
        xticks=np.arange(4),
        xticklabels=["第 1 帧", "第 2 帧", "第 3 帧", "第 4 帧"],
        xlabel="每四帧保留哪一帧（另保留首尾）",
        ylabel="降频积分角减全量积分角  /  °",
    )
    d.axhline(0, color=GREY, lw=0.8)
    d.set_title("D    12 月 12 日实录，取样相位会改变角度", loc="left", pad=10)
    d.legend(loc="upper right", ncol=2, fontsize=10)
    save(
        fig,
        "IMU取样与三圈转向.png",
        "A–C 使用原驱动时序。虚线为 ±2° 仿真开发带。D 以原频积分为参照，端点为板端指令起步与归零前最后一帧，未使用外部姿态真值。",
    )


if __name__ == "__main__":
    sensor()
