"""Offline paired replay of already recorded P30W waypoint approaches. No device or training."""

from argparse import ArgumentParser
import json
import sys
from entry_proof import replay, VERSIONS, failing
from queue_totals import checks
from review import check


def parser():
    p = ArgumentParser(
        allow_abbrev=False,
        description="本机 MuJoCo 逐条重跑原版与经过点减速试验。仅限已有记录。",
    )
    p.add_argument(
        "--case", required=True, help="双段转向复核页中的编号，如 short-02073"
    )
    p.add_argument(
        "--model",
        required=True,
        choices=VERSIONS,
        help="horizon 固定减速时域，ramp 离散斜坡，entry_room 预留重启差速",
    )
    p.add_argument("--json", action="store_true", help="输出结构化结果")
    return p


def report(code, phase, key, pair):
    label, (s, mu, z, n, g, m) = key
    data = []
    for proof, r, d in pair:
        v = checks(r)
        data.append(
            dict(
                version=r["version"],
                passed=not v["fail"],
                causes=failing(r),
                limits=proof,
                entry_ticks=[int(d[f]) for f in ("waypoint", "start", "off")],
                deg={
                    k: float(r[k])
                    for k in (
                        "first_goal",
                        "last_goal",
                        "first_error",
                        "gap_turn",
                        "short_error",
                        "error",
                        "late_error",
                        "relative_error",
                    )
                },
                active_s=float(r["first_s"]) + float(r["active_s"]),
                xy_cm=100 * float(r["max_xy"]),
                rl20_n=float(r["cycle_rl_20n"]),
                wz=v["peak"],
                heading=v["heading"],
                wheel_peak=v["wheel_max"],
                projections=int(r.get("projections_joint", 0)),
                joint_tick=int(r.get("initial_fix", -1)),
                imu=r["packet_hash"],
                mit=r["final_mit"],
            )
        )
    a, b = data
    check(a["version"] == "fading" and b["version"] in VERSIONS, "wrong branches")
    for k in ("first_goal", "last_goal"):
        check(a["deg"][k] == b["deg"][k], "goal mismatch")
    check(
        all(v["entry_ticks"][1] - v["entry_ticks"][0] == g for v in data),
        "wrong interval",
    )
    return dict(
        case=code,
        phase=phase,
        simulator="MuJoCo",
        hardware=False,
        training=False,
        deployable=False,
        holdout_read=False,
        matched=True,
        moves=[n, g, m],
        mu=mu,
        delay=label,
        sign=s,
        requested_rate=z,
        tracking_ticks=b["entry_ticks"],
        original_passed=a["passed"],
        candidate_passed=b["passed"],
        cause=b["causes"],
        runs=data,
    )


def load(code, model):
    stage, k, items = replay(code, model)
    return report(code, stage, k, items)


def state(result):
    return 0 if result["candidate_passed"] else 1


def render(s):
    a, b = s["runs"]
    angles = a["deg"]
    lines = [
        f"仅仿真　{s['case']}　μ={s['mu']}　{s['delay']}　两版均已重跑并与原始记录核对。",
        f"首段 {angles['first_goal']:+.3f}°，零请求 {s['moves'][1] * 20} ms，第二段 {angles['last_goal']:+.3f}°，整程目标 {angles['first_goal'] + angles['last_goal']:+.3f}°。",
    ]
    for v in s["runs"]:
        x = v["deg"]
        p = v["limits"]
        status = (
            "通过本条" if v["passed"] else "未通过本条 (" + ", ".join(v["causes"]) + ")"
        )
        lines += [
            f"{v['version']}　{status}",
            f"  主动 {v['active_s']:.2f} s　经过点偏差 {x['first_error']:+.3f}°　停顿余转 {x['gap_turn']:+.3f}°　重启后相对偏差 {x['relative_error']:+.3f}°（4 s）",
            f"  整程角差　1.5 s {x['short_error']:+.3f}°　4 s {x['error']:+.3f}°　10 s {x['late_error']:+.3f}°",
            f"  机身 Z / 航向峰值 {v['wz']:.5f} / {v['heading']:.5f} rad/s　轮速目标峰值 {v['wheel_peak']:.5f} rad/s",
            f"  重启后平移峰值 {v['xy_cm']:.2f} cm　左后轮 20 ms 平均力峰值 {v['rl20_n']:.2f} N　四轮瞬时最坏 {p['load']:.2f} N",
        ]
        if p["wheel"]:
            lines.append(
                f"  轮速触界 {p['wheel']} 次，首次在第 {p['wheel_tick']} 拍的 {p['wheel_motor']} 轮，首拍为 0。"
            )
        if v["projections"]:
            lines.append(
                f"  预留重启差速 {v['projections']} 次，首次第 {v['joint_tick']} 拍。"
            )
    lines.append("检查包含停稳窗口，未启动训练或访问实机。")
    return "\n".join(lines)


def main(argv):
    a = parser().parse_args(argv)
    try:
        result = load(a.case, a.model)
        print(
            json.dumps(result, allow_nan=False, ensure_ascii=False)
            if a.json
            else render(result)
        )
        return state(result)
    except (
        AssertionError,
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        TypeError,
    ) as err:
        print("未完成该项复核，" + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
