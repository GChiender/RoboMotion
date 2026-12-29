"""P30W 模拟器。仅重做本地 MuJoCo 运动，正角左转，负角右转。"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import from_stand
import full_imu
import imu_quadrature
import independent
from delay_check import CONDITIONS, delayed
from measure import sim, tl
from heading_total import Braked, score, success
from route_probe import motion
from net_stop import StopRoute
from stand_guard import Gate, inspect_tail, late_issues
from pair_rule import model as braking_controller

from one_step import Conservative
from interior import variant
from fading import Fading

GUARD = "clock"
from driver_witness import CRITICAL
from driver_balance import TOUCH
from rebound import SLOW, RIGHT

REPRODUCE = {
    "advance": "all_4ms",
    "midturn": "all_4ms",
    "rebound": "thigh_late",
    "spring": "all_late",
    "peak": "all_4ms",
    "settle": "all_4ms",
    "drift": "hip_late",
}
EXAMPLES = {
    "advance": (-1, 0.7, 1.3, 152, 1, 36),
    "midturn": (-1, 0.9, 1.3, 163, 1, 50),
    "rebound": (-1, 0.9, 1.3, 181, 20, 50),
    "spring": (1, 0.9, -1.3, 181, 20, 38),
    "peak": CRITICAL,
    "settle": SLOW,
    "drift": RIGHT,
    "touch": TOUCH,
    "long20": full_imu.LONG,
    "reverse20": (-1, 0.9, -1.3, 150, 1, 50),
    "continue40": (1, 0.9, -1.3, 150, 2, 150),
}


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--case",
        help="复跑本地汇总表中的固定编号，如 focus-00001，仅允许另存输出或 JSON",
    )
    mode.add_argument("--angle", type=float, help="从静止发出的单段转角，单位为度")
    mode.add_argument(
        "--roundtrip",
        type=float,
        help="先转给定角度，发零 4 s 后在同一仿真中反向转回相同角度",
    )
    mode.add_argument(
        "--example",
        choices=tuple(EXAMPLES),
        help="复跑整段航向示例（advance 为 0.7，其余为 0.9）",
    )
    p.add_argument("--mu", type=float, help="单段仿真摩擦系数，默认 0.7")
    p.add_argument(
        "--delay",
        choices=CONDITIONS,
        help="驱动队列，advance、peak、midturn 和 settle 默认全轴延后 4 ms，drift 默认髋延后 1 ms，spring 默认全轴延后 1 ms，rebound 默认大腿延后 1 ms，其余为名义值",
    )
    p.add_argument("--hz", type=int, choices=(50, 200), help="积分采样频率，默认 200")
    rule = p.add_mutually_exclusive_group()
    rule.add_argument(
        "--fine-stop",
        action="store_true",
        help="从静立单独转角时，检查小于一拍请求的髋部预估，附加 10 s 末窗核对",
    )
    rule.add_argument(
        "--planned",
        action="store_true",
        help="双段转向，检查中段角速度、两拍回摆和髋部预估减弱，保留 10 s 零请求",
    )
    rule.add_argument(
        "--sustained",
        action="store_true",
        help="双段转向，启用中段预判和发零前连续两拍的回摆判断，保留 10 s 零请求",
    )
    rule.add_argument(
        "--refined",
        action="store_true",
        help="在双段制动修正上增加髋部回摆判断，最多延后 20 ms 发零",
    )
    rule.add_argument(
        "--guarded",
        action="store_true",
        help="复验双段转向制动修正，自动检查归零后 10 s",
    )
    p.add_argument(
        "--tail10", action="store_true", help="双段示例继续保持零输入，另查 10 s 末窗"
    )
    p.add_argument("--output", type=Path, help="另存到全新目录，省略时不写文件")
    p.add_argument("--json", action="store_true", help="输出机器可读摘要")
    a = p.parse_args(argv)
    if a.case is not None:
        from motion_catalog import decode

        if (
            a.hz is not None
            or a.mu is not None
            or a.delay is not None
            or any(
                (a.planned, a.sustained, a.guarded, a.refined, a.tail10, a.fine_stop)
            )
        ):
            p.error("按记录复跑不能修改仿真条件")
        try:
            decode(a.case)
        except ValueError as err:
            p.error(str(err))
        return a
    if a.fine_stop and (a.angle is None or a.hz == 50):
        p.error("仅支持从静立开始的 200 Hz 单段目标角")
    a.delay = a.delay or REPRODUCE.get(a.example, "nominal")
    a.guarded = a.guarded or a.refined or a.sustained or a.planned
    a.rule = (
        "fading"
        if a.planned
        else "sustained"
        if a.sustained
        else "quantum"
        if a.refined
        else GUARD
        if a.guarded
        else "baseline"
    )
    a.tail10 = a.tail10 or a.guarded
    if a.tail10 and (not a.example or a.hz == 50):
        p.error("制动修正和延长静稳检查只支持 200 Hz 双段示例")
    if a.example:
        if a.mu is not None:
            p.error("双段示例使用各自固定的摩擦值")
        a.mu = EXAMPLES[a.example][1]
        a.hz = a.hz or 200
    else:
        degrees = a.angle if a.roundtrip is None else a.roundtrip
        if not 0.0 < abs(degrees) <= 1080.0:
            p.error("需要非零、有限、绝对值不超过 1080° 的转角")
        if a.mu is None:
            a.mu = 0.7
        if not 0.5 <= a.mu <= 0.9:
            p.error("本仿真只支持摩擦系数 0.5 到 0.9")
        if a.hz is None:
            a.hz = 200
    return a


def reserve(path):
    if path is None:
        return None
    path = path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path.mkdir(parents=True, exist_ok=False)
    return path


def summary(task, mu, label, hz, data):
    return dict(
        simulator="MuJoCo",
        hardware=False,
        training=False,
        task=task,
        mu=mu,
        delay=label,
        controller_hz=50,
        imu_hz=hz,
        records=data,
        all_pass=bool(data) and all(r["passed"] for r in data),
    )


def render(s):
    out = [
        f"仅 MuJoCo 仿真，μ={s['mu']:g}，控制 50 Hz，惯性积分 {s['imu_hz']} Hz，驱动时序 {s['delay']}。"
    ]
    if s.get("matched"):
        out.append(f"编号 {s['case']}，IMU、MIT、指令与全部计分字段均已复现。")
    if s.get("fine_stop"):
        out.append(f"启用小幅髋预估检查，额外保留 {s['extra_ticks']} 拍最低档请求。")
    if "within_one" in s:
        out.append(
            "回零后三个静稳窗都满足 ±1°。"
            if s["within_one"]
            else "回零后三个静稳窗未全部满足 ±1°，另按 ±2° 计分。"
        )
    if s.get("guarded"):
        out.append("已开启按传感器时延约束的制动修正，保持零请求至 10 s。")
    if s.get("brake_rule") in ("sustained", "fading"):
        out.append(
            f"中段提前保护 {s['interior_steps']} 拍，末段采用连续两拍的回摆判断。"
        )
    if s.get("fading_hold"):
        out.append("同向髋部预估减弱，保留 20 ms 低速请求。")
    elif s.get("brake_rule") in ("quantum", "sustained", "fading"):
        out.append(
            "预计回摆足以多保留 20 ms 低速请求。"
            if s["extra_ticks"]
            else "未触发额外的 20 ms 低速请求。"
        )
    for item in s["records"]:
        q = item["metrics"]
        if s["task"] in ("angle", "roundtrip"):
            out.append(
                f"目标 {item['goal']:+.3f}°，经过 {q['active_s']:.2f} s 后请求归零，当时已转 {q['at_zero']:+.3f}°。"
            )
            label = "停稳角" if q["quiet4000"] else "末窗角（未静稳）"
            late = f"，10 s 误差 {q['late_deg']:+.3f}°" if "late_deg" in q else ""
            out.append(
                f"归零后 1.5 s 误差 {q['short_deg']:+.3f}°，4 s {label} {q['final_deg']:+.3f}°，误差 {q['error_deg']:+.3f}°{late}。"
            )
            out.append(
                f"机身和航向峰值 {q['peak_wz']:.4f} / {q['peak_heading']:.4f} rad/s，最大平移 {100 * q['max_xy']:.2f} cm。"
            )
            out.append(
                f"左后轮全周期峰值 {q['rl_n']:.1f} N，20 ms 均值峰值 {q['rl_20n']:.1f} N。"
            )
        else:
            out.append(
                f"目标 {q['first_goal']:+.3f}° 接 {q['last_goal']:+.3f}°，合计 {q['target_deg']:+.3f}°，中间零请求 {item['gap_ms']} ms，期间余转 {q['gap_turn']:+.3f}°。"
            )
            out.append(
                f"两段主动时间 {q['first_s']:.2f} / {q['active_s']:.2f} s，首段经过点误差 {q['first_error']:+.3f}°，第二段相对误差 {q['relative_error']:+.3f}°。"
            )
            early = "" if q["short_quiet"] else "（未静稳）"
            label = "停稳角" if q["quiet500"] else "末窗角（未静稳）"
            out.append(
                f"归零后 1.5 s 整段误差 {q['short_error']:+.3f}°{early}，4 s {label} {q['final_deg']:+.3f}°，整段误差 {q['error']:+.3f}°。"
            )
            out.append(
                f"机身和航向峰值 {q['cycle_wz']:.4f} / {q['cycle_psi_dot']:.4f} rad/s，重启后最大平移 {100 * q['max_xy']:.2f} cm。"
            )
            out.append(
                f"左后轮全周期峰值 {q['cycle_rl_n']:.1f} N，20 ms 均值峰值 {q['cycle_rl_20n']:.1f} N。"
            )
            if "late_error" in q:
                out.append(
                    f"10 s 整段误差 {q['late_error']:+.3f}°，相对 4 s 漂移 {q['late_drift']:+.3f}°。末窗"
                    + ("静稳。" if q["late_still"] else "未静稳。")
                )
            if max(q["cycle_wz"], q["cycle_psi_dot"]) > 1.30:
                out.append("实际角速度超过 1.30 rad/s。")
            if "final_peak" in q:
                out.append(f"轮速目标峰值 {q['final_peak']:.4f} rad/s。")
        out.append(
            f"关节限矩计数 {q['clips']}，轮速触界计数 {q['pre']} / {q['wheel']}。"
        )
    if s["task"] == "roundtrip":
        out.append(
            "首段未通过，反向段未开始。"
            if len(s["records"]) != 2
            else f"两段在同一个仿真中连续完成，最终相对起点的展开航向 {s['net_deg']:+.3f}°。"
        )
    out.append(
        ("通过" if s["all_pass"] else "未通过")
        + "本次仿真检查。没有触发训练或真机动作。"
    )
    if "saved" in s:
        out.append("本次目录 " + s["saved"])
    return "\n".join(out)


def evaluate(a):
    if a.case is not None:
        from motion_catalog import replay

        return replay(a.case)
    traces = []
    records = []
    net = None
    with patch.object(independent, "World", delayed(independent.World, a.delay)):
        if a.example:
            k = EXAMPLES[a.example]
            if a.hz == 200:
                with patch.object(
                    full_imu,
                    "Braked",
                    braking_controller(GUARD) if a.guarded else Braked,
                ):
                    d, plan, info = full_imu.motion(
                        k,
                        tail=500 if a.tail10 else 200,
                        route={
                            "fading": Fading,
                            "sustained": variant("midpoint"),
                            "quantum": Conservative,
                            GUARD: Gate,
                            "baseline": full_imu.FineRoute,
                        }[a.rule],
                    )
                v = full_imu.evaluate(k, d, plan, info)
                if a.tail10:
                    v.update(inspect_tail(d, v["target_deg"]))
            else:
                d, plan, info = motion(k, StopRoute, tail=200)
                v = dict(**score(d, plan), status=plan.status, zero_ticks=200)
            passed = success(v) and not (a.tail10 and late_issues(v))
            records.append(dict(metrics=v, gap_ms=k[4] * 20, passed=passed))
            traces.append(d)
            task = a.example
        else:
            pair = a.roundtrip is not None
            task = "roundtrip" if pair else "angle"
            tail = 200 if pair else 500
            with independent.setup({}, None, tail):
                w = sim.warm(a.mu, [], Braked)
                fn = imu_quadrature.measure if a.hz == 200 else from_stand.movement
                for goal in [a.roundtrip, -a.roundtrip] if pair else [a.angle]:
                    if a.fine_stop:
                        from short_forecast import Small

                        plans = []

                        def create(g, ctrl):
                            state = Small(g, ctrl)
                            plans.append(state)
                            return state

                        v, d = imu_quadrature.measure(w, goal, tail, cls=create)
                    else:
                        v, d = fn(w, goal, tail)
                    ok = from_stand.classify(v) == "ok"
                    if not pair:
                        from fine_heading import score as single_score

                        windows = single_score(v)
                        ok = bool(windows["within_two"])
                    records.append(dict(goal=goal, metrics=v, passed=ok))
                    traces.append(d)
                    if not ok:
                        break
            if pair and len(traces) == 2:
                joined = np.concatenate([d["yaw"] for d in traces])
                net = float(np.median(np.degrees(np.unwrap(joined - joined[0]))[-25:]))
    data = summary(task, a.mu, a.delay, a.hz, records)
    if a.example:
        data.update(
            guarded=a.guarded,
            brake_rule=a.rule,
            interior_steps=plan.interior_steps if a.sustained or a.planned else 0,
            fading_hold=bool(a.planned and plan.area_veto),
            extra_ticks=int(
                (a.planned or a.sustained or a.refined) and plan.held is not None
            ),
            zero_observation_s=10 if a.tail10 else 4,
        )
    if task == "angle":
        data.update(
            within_one=bool(windows["within_one"]),
            fine_stop=a.fine_stop,
            extra_ticks=int(a.fine_stop and plans[0].held),
            zero_observation_s=10,
        )
    if net is not None:
        data["net_deg"] = net
    return json.loads(
        json.dumps(data, allow_nan=False, default=lambda v: v.item())
    ), traces


def main(argv):
    a = parse(argv)
    try:
        if a.output and a.output.expanduser().exists():
            raise FileExistsError("请选择新目录")
        s, traces = evaluate(a)
        folder = reserve(a.output)
        if folder:
            s.update(saved=str(folder))
            for i, d in enumerate(traces, 1):
                name = f"motion_{i}.npz" if a.roundtrip is not None else "motion.npz"
                with (folder / name).open("xb") as f:
                    np.savez_compressed(f, **d)
            tl.dump(folder / "report.json", s)
        print(
            json.dumps(s, ensure_ascii=False, allow_nan=False) if a.json else render(s)
        )
        return 0 if s["all_pass"] else 1
    except (OSError, ValueError, AssertionError, KeyError, RuntimeError) as err:
        print("仿真未完成，" + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
