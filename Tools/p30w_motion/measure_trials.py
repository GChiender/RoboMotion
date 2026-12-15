#!/usr/bin/python3 -B
"""P30W 离线转角与一米位移量测。只读已采集的文件，不连接或控制实机。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

ANGLES = (10, 15, 30, 60, 90, 180, 360)
LEVELS = (.52, .57, .60, .70)
SIDES = ("左", "右")
NS = 1_000_000_000
INPUT_ERRORS = (ValueError, KeyError, TypeError, OSError, OverflowError, csv.Error)


def plan():
    sequence = [dict(folder="01_左旋3圈", angle_deg=1080), dict(folder="02_右旋3圈", angle_deg=-1080)]
    for repeat in (1, 2, 3):
        for sign, name in ((1, "前进"), (-1, "后退")):
            sequence.append(dict(folder=f"{len(sequence)+1:02d}_{name}1米_{repeat}", signed_x_m=sign))
    return dict(
        motion_enabled=False,
        note="只读测量清单。各段独立记录，正角左转。档位是指令幅值，实际位移和速度须用标定后的外部坐标。",
        sequence=sequence,
        rotations=[dict(angle_deg=d*s, status="unmeasured") for d in ANGLES for s in (1,-1)],
        lateral=[dict(side=s, input_m_s=v, target_m=1., status="unmeasured") for v in LEVELS for s in SIDES],
    )


def _trajectory(path):
    t, x, y, yaw = [], [], [], []
    previous = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["board_ns","x_m","y_m","yaw_deg","valid"]:
            raise ValueError("外部轨迹字段不符")
        for r in rows:
            time = int(r["board_ns"])
            a, b, h = (float(r[key]) for key in ("x_m", "y_m", "yaw_deg"))
            if time <= 0 or r["valid"] != "1" or None in r or not all(map(math.isfinite, (a,b,h))):
                raise ValueError("外部轨迹含无效点")
            if t and not 0 < time - t[-1] <= 150_000_000:
                raise ValueError("外部轨迹时钟逆序、重复或缺口超过 150 ms")
            angle = h if previous is None else yaw[-1] + math.remainder(h-previous,360.)
            if yaw and abs(angle - yaw[-1]) >= 90:
                raise ValueError("外部方向跳变")
            previous = h
            t.append(time)
            x.append(a)
            y.append(b)
            yaw.append(angle)
    if not t or t[-1]-t[0] < 1_200_000_000:
        raise ValueError("外部位置记录太短")
    n = sum(time <= t[0]+NS//2 for time in t)
    k = sum(time >= t[-1]-NS//2 for time in t)
    for span in (slice(n), slice(-k,None)):
        if (len(x[span]) < 5 or t[span][-1]-t[span][0] < 350_000_000
                or any(max(v[span])-min(v[span]) > limit for v, limit in ((x,.01),(y,.01),(yaw,1.)))):
            raise ValueError("外部轨迹首尾半秒不满足静止筛查")
    x0,y0,h0 = (median(v[:n]) for v in (x,y,yaw))
    c,s = math.cos(math.radians(h0)), math.sin(math.radians(h0))
    front = [(a-x0)*c+(b-y0)*s for a,b in zip(x,y)]
    left = [-(a-x0)*s+(b-y0)*c for a,b in zip(x,y)]
    if not all(map(math.isfinite,front+left+yaw)):
        raise ValueError("外部位姿计算失败")
    return t,front,left,[a-h0 for a in yaw],k


def _crossing(t, progress, mark):
    for i in range(1,len(t)):
        a,b = progress[i-1:i+1]
        if a < mark-1e-9 <= b and b > a:
            f = min(1.,max(0.,(mark-a)/(b-a)))
            return ((t[i-1]-t[0]) + f*(t[i]-t[i-1])) / NS
    return None


def displacement(path, direction, level=None):
    t,x,y,yaw,k = _trajectory(path)
    lateral = direction in SIDES
    sign = 1 if direction in ("前","左") else -1
    progress = [sign*v for v in (y if lateral else x)]
    a,b,c = (_crossing(t,progress,mark) for mark in (.1,.9,1.))
    speed = .8/(b-a) if a is not None and b is not None and b>a else None
    return dict(status="available", source="external_pose", direction=direction,
                labeled_input_m_s=level, command_verified=False, target_m=1.,
                samples=len(t), start_board_ns=t[0], end_board_ns=t[-1],
                signed_forward_m=median(x[-k:]), signed_lateral_m=median(y[-k:]),
                peak_abs_forward_m=max(map(abs,x)), peak_abs_lateral_m=max(map(abs,y)),
                first_1m_since_clip_s=c, middle_speed_m_s=speed, peak_along_target_m=max(progress),
                settled_error_m=median(progress[-k:])-1., settled_yaw_change_deg=median(yaw[-k:]),
                peak_abs_yaw_deg=max(map(abs,yaw)))


def rotation(path, target, pose=None):
    from measure_yaw_trial import measure_yaw_trial
    report = measure_yaw_trial(path,target)
    report["comparison_only"] = True
    if pose and report["status"] == "available":
        t,x,y,yaw,k = _trajectory(pose)
        if max(abs(t[0]-report["start_board_ns"]), abs(t[-1]-report["end_board_ns"])) > 150_000_000:
            raise ValueError("外部轨迹与 IMU 不在同一动作时间窗")
        report["center"] = dict(peak_drift_m=max(map(math.hypot,x,y)),
                                settled_drift_m=math.hypot(median(x[-k:]),median(y[-k:])),
                                external_yaw_deg=median(yaw[-k:]))
    return report


def series(root):
    if not root.is_dir():
        raise ValueError("缺少组目录")
    trials = []
    end = None
    for task in plan()["sequence"]:
        folder = root / task["folder"]
        pose = folder / "pose.csv"
        raw = folder / "raw.jsonl.gz"
        turn = "angle_deg" in task
        try:
            if not (raw if turn else pose).is_file():
                item = dict(status="missing")
            else:
                item = (rotation(raw,task["angle_deg"],pose if pose.is_file() else None)
                        if turn else displacement(pose,"前" if task["signed_x_m"]>0 else "后"))
                if item["status"] == "available":
                    if end is not None and item["start_board_ns"] <= end:
                        raise ValueError("数据重用、时间重叠或时序不符")
                    end = item["end_board_ns"]
        except INPUT_ERRORS as exc:
            item = dict(status="unavailable",issues=[str(exc)])
        trials.append(dict(task=task,**item))
    return dict(status="available" if all(r["status"]=="available" for r in trials) else "unavailable",
                trials=trials, motion_enabled=False, acceptance_verified=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true",help="预览测量清单")
    group.add_argument("--series",type=Path,help="八段离线记录的根目录")
    group.add_argument("--angle",type=int,choices=[d*s for d in (*ANGLES,1080) for s in (1,-1)],help="对比角度，左正右负")
    group.add_argument("--side",choices=SIDES,help="侧移方向，配合 --pose 和 --level")
    group.add_argument("--straight",choices=("前","后"),help="纵向，配合 --pose")
    p.add_argument("--level",type=float,choices=LEVELS,help="人工标注的横移输入幅值")
    p.add_argument("--raw",type=Path,help="单次转向原始 raw.jsonl.gz，包含前后静止段")
    p.add_argument("--pose",type=Path,help="外部标定机身中心 CSV，board_ns,x_m,y_m,yaw_deg,valid")
    args = p.parse_args(argv)
    try:
        if args.plan or args.series:
            if any(v is not None for v in (args.level,args.raw,args.pose)):
                p.error("清单和整组复核不接受单段参数")
            report = plan() if args.plan else series(args.series)
        elif args.side or args.straight:
            if args.pose is None or bool(args.side) != bool(args.level) or args.raw is not None:
                p.error("位移测量需要 --pose，只有侧移需要 --level")
            report = displacement(args.pose,args.side or args.straight,args.level)
        else:
            if not args.raw or args.level is not None:
                p.error("测角需要 --raw，不接受 --level")
            report = rotation(args.raw,args.angle,args.pose)
    except INPUT_ERRORS as exc:
        report = dict(status="unavailable",issues=[str(exc)])
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return 2 if report.get("status")=="unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
