#!/usr/bin/python3 -B
"""使用 P30W 原厂整机速度接口，在已开启的同步采集场次中按动作补录。"""

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from auto_action_drive import (
    TURN_ACTION,
    ACTIONS,
    AXIS_ACTIONS,
    PRE_S,
    POST_S,
    RATE_HZ,
    execute as execute_motion,
    fixed_schedule,
    move_ticks,
)
import 分动作采集 as CLIPS
from auto_action_turn import (
    SETTLED_ANGLE_PROFILE, SETTLED_ANGLE_V2, TIMEOUT_S, resolve_settled_angle, turn_degrees, turn_name, turn_profile,
    settled_calibration_runs, validate_settled_angle,
)

NS = 1_000_000_000
SE2 = "latentos/mc/se2_velocity_command"
OUTPUT = "自动补录"
CAMERAS = ("video0", "video2")
DEVICE = "P30W-C0-HW0D3"
COLLECTOR = "p30w_auto_actions"
READ = CLIPS.read_json


def atomic_json(path, value):
    """Commit a full record in one rename for concurrent readers."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def exclusive_trial(session):
    # Also used by crash recovery. Manual markers share marker.lock separately.
    with (session / "自动补录.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("另一个自动动作正在运行。") from None
        yield


def check_recorder(session):
    with (session / "record.lock").open("r") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise ValueError("采集进程已经退出。")


@lru_cache(maxsize=24)
def _last_discontinuity(path, topics, signature):
    # Recorder journals are append-only. Reuse the last scan until the file changes.
    latest = (0, "")
    with path.open("rb") as journal:
        for line in journal:
            if not line.endswith(b"\n"):
                break
            event = json.loads(line)
            kind = event["event"]
            if kind in (
                "capture_start",
                "capture_stop",
                "ssh_up",
                "ssh_down",
                "transport_up",
                "transport_down",
            ) or (
                kind
                in (
                    "udp_sequence_discontinuity",
                    "queue_loss",
                    "topic_silent",
                    "topic_resumed",
                )
                and event.get("topic") in (None, *topics)
            ):
                latest = max(
                    latest,
                    (
                        max(
                            event["host_mono_ns"],
                            event.get("gap_end_mono_ns", 0),
                            event.get("last_mono_ns", 0),
                        ),
                        kind,
                    ),
                )
    return latest


def check_run_events(session, source, after_ns):
    # Directed telemetry and the primary command/transport can fail independently.
    streams = {source: CLIPS.TOPICS, session: (SE2,)}
    if source == session:
        streams[session] = (*CLIPS.TOPICS, SE2)
    for parent, topics in streams.items():
        for filename in ("events.jsonl", "tunnel.jsonl"):
            path = parent / filename
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            stamp, kind = _last_discontinuity(
                path, topics, (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            )
            if stamp >= after_ns:
                raise ValueError(f"动作期间出现采集链路事件 {kind}（{parent.name}）。")


def health(session, source, *, opening, after_ns=0, strict_60=False):
    if not (CLIPS.online(session) and CLIPS.online(source)):
        raise ValueError("主场或选定遥测源已断流。")
    meta = READ(session / "session.json")
    source_meta = READ(source / "session.json")
    if meta["device"] != DEVICE or meta.get("transport") != "pinned_ssh":
        raise ValueError("该场次的设备或 SSH 身份未经核验。")
    if source_meta["device"] != DEVICE or (
        source != session and source_meta.get("parent_capture_id") != meta["capture_id"]
    ):
        raise ValueError("选定的遥测源不属于本场 P30W。")
    sc = READ(session / "capture.json")
    se2_time = sc["last_seen_mono_ns"].get(SE2, 0)
    if not 0 <= sc["updated_mono_ns"] - se2_time <= 300_000_000:
        raise ValueError("主场没有新鲜的仲裁后速度指令。")
    if not all(CLIPS.recent_camera(session, c, max_age_s=0.5) for c in CAMERAS):
        raise ValueError("双路相机最近 0.5 秒内未同时写入有效图像。")
    align = READ(session / "同步影像/时间对齐/实时核对.json")
    if not 0 <= time.time_ns() - align["checked_host_unix_ns"] < 35 * NS or not all(
        align["cameras"].get(c, {}).get("counts", {}).get("matched", 0) for c in CAMERAS
    ):
        raise ValueError("双路逐帧 IMU 索引尚未就绪。")
    status = READ(source / "三路严格稳定监测/当前状态.json")
    if (
        status["session_id"] != source_meta["capture_id"]
        or not status.get("telemetry_fresh")
        or not status.get("capture_alive")
        or not 0 <= time.time_ns() - status["checked_unix_ns"] < 2 * NS
    ):
        raise ValueError("当前场次的三路遥测核验已过期。")
    window = status.get("window_s")
    if type(window) not in (int, float) or not math.isfinite(window) or window <= 0:
        raise ValueError("三路当前还没有共同的有效样本窗口（可能刚断流或 IMU 冻结）。")
    if strict_60 and (not status.get("ready_60s") or window < 60):
        raise ValueError(f"当前三路连续 {window:.2f} 秒，严格模式需通过 60 秒核验。")
    if after_ns:
        if any(f.get("host_ns", 0) >= after_ns for f in status.get("last_faults", [])):
            raise ValueError("动作期间三路遥测出现新缺口。")
        check_run_events(session, source, after_ns)
    return status


class WindowPending(ValueError):
    """Capture is still running but the current opening gate has not passed."""


def ready_source(session, *, strict_60=False):
    check_recorder(session)
    reasons = []
    for source in (session / "定向遥测实录", session):
        if not (source / "capture.json").is_file():
            continue
        try:
            status = health(session, source, opening=True, strict_60=strict_60)
        except (ValueError, OSError, KeyError) as exc:
            reasons.append(f"{source.name}：{exc}")
        else:
            return source, status
    raise WindowPending("同步采集未就绪。" + "；".join(reasons))


def choose_source(session, *, strict_60=False):
    return ready_source(session, strict_60=strict_60)[0]


def wait_ready(session, *, strict_60=False):
    meta = READ(session / "session.json")
    if (
        not meta.get("capture_id")
        or meta.get("device") != DEVICE
        or meta.get("transport") != "pinned_ssh"
        or meta.get("source_kind") != "real"
        or meta.get("boot_id") != CLIPS.TOOLS["BOOT"].read_text().strip()
    ):
        raise ValueError("请选择本次开机已核验身份的 P30W 实机场次。")
    rule = "严格 60 秒" if strict_60 else "实时有效"
    print(f"只读等待本场开场条件（{rule}），Ctrl+C 取消。场次 {session}", flush=True)
    last_notice = None

    def check_scene():
        if READ(session / "session.json")["capture_id"] != meta["capture_id"]:
            raise ValueError("采集场次已更换，等待已结束。")
        if READ(session / "capture.json")["state"] != "recording":
            raise ValueError("本场已结束录制。")

    try:
        while True:
            check_scene()
            try:
                source, status = ready_source(session, strict_60=strict_60)
            except WindowPending as exc:
                now = time.monotonic()
                if last_notice is None or now - last_notice >= 5:
                    print(exc, flush=True)
                    last_notice = now
                time.sleep(0.5)
                continue
            check_scene()
            check_recorder(session)
            print(
                f"采集开场已就绪。三路遥测源 {source.name} 连续 {status['window_s']:.2f} 秒。",
                flush=True,
            )
            return 0
    except KeyboardInterrupt:
        print("已取消只读等待。", flush=True)
        return 130


def action_parameters(action, *, turn_rate=None, settled_angle=False):
    degrees = turn_degrees(action)
    control_profile = resolve_settled_angle(settled_angle)
    calibration = {}
    if control_profile:
        validate_settled_angle(degrees, turn_rate, control_profile)
        runs = settled_calibration_runs(degrees, control_profile)
        calibration["control_profile"] = control_profile
        if control_profile == SETTLED_ANGLE_PROFILE:
            calibration["calibration_run_uuid"] = runs[0]
        else:
            calibration["calibration_run_uuids"] = list(runs)
    if degrees is not None:
        profile = turn_profile(degrees, turn_rate)
        return dict(
            target=dict(
                x=0.0, y=0.0, relative_yaw_deg=degrees, tolerance_deg=profile.tolerance_deg
            ),
            schedule=dict(
                rate_hz=RATE_HZ,
                fast_yaw_rad_s=profile.rates[0] if len(profile.rates) > 1 else None,
                slow_yaw_rad_s=profile.rates[-1],
                **({"requested_turn_rate_rad_s": turn_rate} if turn_rate is not None else {}),
                **calibration,
                timeout_s=TIMEOUT_S,
            ),
        )
    pre, move, post = fixed_schedule(action)
    return dict(
        target=dict(zip(("x", "y", "yaw"), ACTIONS[action])),
        schedule=dict(
            pre_s=pre[2] / RATE_HZ,
            move_s=move[2] / RATE_HZ,
            post_s=post[2] / RATE_HZ,
            rate_hz=RATE_HZ,
        ),
    )


def reserve(session, source, action, *, strict_60=False, turn_rate=None, settled_angle=False):
    with CLIPS.TOOLS["marker_lock"](session):
        pairs = CLIPS.TOOLS["action_pairs"](session)
        if any(end is None for _, end in pairs.values()):
            raise ValueError("本场已有未结束的动作标记。")
        root = session / OUTPUT
        root.mkdir(exist_ok=True)
        index = 1
        while True:
            name = f"{action}_{index:03d}"
            trial = root / name
            if (
                name not in pairs
                and not trial.exists()
                and not (session / "分动作数据" / name).exists()
            ):
                break
            index += 1
        trial.mkdir(mode=0o700)
        marker = CLIPS.TOOLS["timestamp"]("start")
        meta = READ(session / "session.json")
        trial_id = uuid.uuid4().hex
        record = dict(
            name=name,
            action=action,
            run_uuid=trial_id,
            capture_id=meta["capture_id"],
            device=meta["device"],
            boot_id=meta["boot_id"],
            urdf_sha256=meta.get("urdf_sha256"),
            source=str(source.relative_to(session)),
            source_capture_id=READ(source / "session.json")["capture_id"],
            start_ns=marker["host_mono_ns"],
            start_unix_ns=marker["host_unix_ns"],
            execution_status="running",
            strict_60=strict_60,
            **action_parameters(action, turn_rate=turn_rate, settled_angle=settled_angle),
        )
        atomic_json(trial / "trial.json", record)
        (trial / "commands.jsonl").touch(exist_ok=False)
        marker.update(name=name, action=action, collector=COLLECTOR, run_uuid=trial_id)
        CLIPS.TOOLS["append"](session / "markers.jsonl", marker)
    return trial, record


def close_trial(session, trial, record, end):
    # If interrupted between these writes, --export reconciles the same end time.
    with CLIPS.TOOLS["marker_lock"](session):
        atomic_json(trial / "trial.json", record)
        bounds = CLIPS.TOOLS["action_pairs"](session).get(record["name"])
        if bounds is None:
            return
        if bounds[0] != record["start_ns"]:
            raise ValueError("同名动作的开始标记与试次不一致。")
        if bounds[1] is not None and bounds[1] != end["host_mono_ns"]:
            raise ValueError("动作结束标记与自动试次记录不一致。")
        if bounds[1] is None:
            end.update(
                name=record["name"], collector=COLLECTOR, run_uuid=record["run_uuid"]
            )
            CLIPS.TOOLS["append"](session / "markers.jsonl", end)


@contextmanager
def command_journal(path):
    """Publish each whole JSONL record to the kernel and sync after the controller exits."""
    with path.open("ab", buffering=0) as file:
        failed = False

        def append(row):
            nonlocal failed
            if failed:
                raise OSError("动作日志写入失败，保留最后一条完整记录")
            line = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            try:
                if os.write(file.fileno(), line) != len(line):
                    raise OSError("动作日志未能写入完整一行")
            except OSError:
                # Do not append past a torn last line; recovery reads the complete prefix.
                failed = True
                raise

        try:
            yield append
        finally:
            os.fsync(file.fileno())


def confirm_axis_site(action):
    """Require a local, per-trial site check before borrowing a velocity source."""
    if not sys.stdin.isatty():
        raise ValueError("纯平移仅限现场交互终端逐次执行，不能排队或通过管道启动。")
    print(f"{action}，SDK 目标 {AXIS_ACTIONS[action]}，持续 {move_ticks(action)/RATE_HZ:g} 秒。"
          "场地总宽仅 2 m 不满足机身四周各 2 m 净空要求。", flush=True)
    try:
        margin = float(input("沿预计运动和制动范围，机身边缘到各侧障碍的最小实测净空（米） "))
        if not math.isfinite(margin) or margin < 2:
            raise ValueError("水平净空不足或无法核实，取消本次动作。")
        answer = input("确认现场允许本档速度、默认行走策略、站稳、平地和制动余量充足、线缆无牵绊、"
                       "人员在范围外、摇杆回中、独立急停可用。输入本次动作全名继续，回车取消 ")
    except EOFError as exc:
        raise ValueError("未完成现场核对。") from exc
    if answer != action:
        raise ValueError("未确认本次动作，已取消。")
    return margin


def run_trial(session, action, connector=None, execute=None, *, strict_60=False, borrow_gamepad=False,
              turn_rate=None, settled_angle=False):
    degrees = turn_degrees(action)
    is_turn = degrees is not None
    profile = resolve_settled_angle(settled_angle)
    if profile:
        validate_settled_angle(degrees, turn_rate, profile)
    if turn_rate is not None:
        turn_profile(degrees, turn_rate)
    if action not in ACTIONS and not is_turn:
        raise ValueError("未知的自动补录动作。")
    if connector is None:
        from auto_action_sdk import open_controller as connector
    if execute is None:
        if is_turn:
            from auto_action_turn import execute_turn as execute
        else:
            execute = execute_motion
    with exclusive_trial(session):
        axis = action in AXIS_ACTIONS
        if axis:
            clearance = confirm_axis_site(action)
        source = choose_source(session, strict_60=strict_60)
        trial, record = reserve(session, source, action, strict_60=strict_60,
                                turn_rate=turn_rate, settled_angle=settled_angle)
        if axis:
            record["operator_reported_clearance_m"] = clearance
            record["operator_confirmed_policy"] = "default"
        last_phase = None

        def journal(row):
            nonlocal last_phase
            if row["event"] == "turn_incomplete":
                record["result"] = {
                    k: v
                    for k, v in row.items()
                    if k not in ("event", "host_mono_ns", "host_unix_ns")
                }
            append_row(row)
            if row["event"] == "sent" and row["phase"] != last_phase:
                last_phase = row["phase"]
                messages = {
                    "pre": "已开始采集，已提交开场零速。",
                    "move": f"已向 SDK 提交{action}目标。",
                    "post": "已提交收尾零速，继续采集。",
                    "abort": "已向 SDK 提交中止零速。",
                }
                print(messages[last_phase], flush=True)

        try:
            print(f"试次目录 {trial}", flush=True)
            options = {"with_imu": True} if is_turn else ({"with_arbiter": True} if axis else {})
            lease = nullcontext(None)
            if borrow_gamepad or axis:
                from auto_velocity_owner import temporary_sdk_velocity

                if not (is_turn or axis):
                    raise ValueError("只有闭环原地转向或纯平移试次支持临时借用手柄速度控制。")
                record["borrow_gamepad"] = borrow_gamepad
                if axis:
                    lease = temporary_sdk_velocity(session, allow_release=borrow_gamepad, require_locomotion=True)
                else:
                    lease = temporary_sdk_velocity(session)
            with command_journal(trial / "commands.jsonl") as append_row, lease as check_owner, connector(session, **options) as ctrl:
                ctrl.check_locomotion()
                health(session, source, opening=True, strict_60=strict_60)
                start = time.monotonic_ns()
                axis_edges = None
                if axis and source != session:
                    from auto_action_edges import DirectedEdgeGuard

                    axis_edges = DirectedEdgeGuard(source, start)
                    record["telemetry_guard"] = "directed_edges_and_monitor"

                def check_motion():
                    if check_owner is not None:
                        check_owner()
                    if axis_edges is not None:
                        axis_edges.check()
                    health(session, source, opening=False, after_ns=start, strict_60=strict_60)

                motion_options = {"turn_rate": turn_rate} if turn_rate is not None else {}
                if is_turn and source != session:
                    from auto_action_edges import DirectedEdgeGuard

                    record["telemetry_guard"] = "directed_edges_and_monitor"
                    motion_options["check_edges"] = DirectedEdgeGuard(source, start).check
                if settled_angle:
                    motion_options["settled_angle"] = settled_angle
                record["result"] = execute(action, ctrl, check_motion, journal, **motion_options)
            record.update(execution_status="finished")
        except BaseException as exc:
            record.update(
                execution_status="interrupted"
                if isinstance(exc, KeyboardInterrupt)
                else "aborted",
                reason=str(exc) or type(exc).__name__,
            )
            exc.trial_directory = trial
            print(f"试次已中止，原始记录位于 {trial}。", file=sys.stderr, flush=True)
            raise
        finally:
            end = CLIPS.TOOLS["timestamp"]("end")
            record.update(end_ns=end["host_mono_ns"], end_unix_ns=end["host_unix_ns"])
            close_trial(session, trial, record, end)
    return trial


def prepare_export(session, trial):
    """Restore only an unlocked trial's recorded time span; never issue commands."""
    rec = READ(trial / "trial.json")
    if (
        rec["name"] != trial.name
        or rec["capture_id"] != READ(session / "session.json")["capture_id"]
    ):
        raise ValueError("试次记录与场次或名称不匹配。")
    # A sealed trial can be exported while a later one is recording.
    if rec["execution_status"] != "running":
        with CLIPS.TOOLS["marker_lock"](session):
            bounds = CLIPS.TOOLS["action_pairs"](session).get(rec["name"])
        if bounds == [rec["start_ns"], rec["end_ns"]]:
            return
    with exclusive_trial(session):
        rec = READ(trial / "trial.json")
        if rec["execution_status"] == "running":
            mono, wall = rec["start_ns"], rec["start_unix_ns"]
            with (trial / "commands.jsonl").open("rb") as file:
                for line in file:
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    if event.get("host_mono_ns", 0) > mono:
                        mono, wall = event["host_mono_ns"], event["host_unix_ns"]
            rec.update(
                end_ns=mono + 1,
                end_unix_ns=wall + 1,
                execution_status="interrupted",
                reason="采集进程提前结束，仅导出至最后一条可核对的记录，实际停稳时刻未知。",
            )
        end = dict(
            event="end", host_mono_ns=rec["end_ns"], host_unix_ns=rec["end_unix_ns"]
        )
        close_trial(session, trial, rec, end)


def export(trial, wait=True):
    from auto_action_data import export_trial

    trial = trial.expanduser().resolve(strict=True)
    if trial.parent.name != OUTPUT:
        raise ValueError(f"请指定 {OUTPUT} 下具体的试次目录。")
    session = trial.parent.parent
    prepare_export(session, trial)
    deadline = time.monotonic() + (120 if wait else 0)
    while True:
        result = export_trial(session, trial)
        if result["status"] != "pending":
            print(f"数据输出 {trial / 'data'}  状态 {result['status']}", flush=True)
            if "axis_check" in result:
                check = result["axis_check"]
                print(f"仲裁目标匹配 {check['matched']} 帧，整窗串轴 {check['cross_axis_count']} 帧，"
                      f"末段回零 {check['final_zero_observed']}。实际地速和物理停稳需独立核实。")
                if check["issues"]:
                    print("核验异常", ", ".join(check["issues"]))
                if "longitudinal_x" in check:
                    for source, label in (("sent", "SDK 提交"), ("observer", "控制端回读"),
                                          ("readback", "母场仲裁原包")):
                        xs = check["longitudinal_x"][source]
                        print(f"{label}共 {xs['samples']} 条，含前进 {xs['forward']} 条、"
                              f"后退 {xs['reverse']} 条。" if xs["samples"] else f"{label}无有效样本。")
                    if result["status"] != "exported":
                        print("试次不完整，无法排除未记录的串轴。")
                response = result.get("axis_response")
                if response and response["status"] == "available":
                    print("末 100 ms 的 MIT 模式", response["tail_100ms"],
                          "首次行走标记延迟（ms）", response["walk_delay_ms"])
                else:
                    print("本段无法可靠判定 MIT 模式或试次不完整，已保留记录。")
            return 0 if result["status"] == "exported" else 2
        if time.monotonic() >= deadline:
            print(f"等待原始分片或逐帧索引，稍后重试 --export {trial}", file=sys.stderr)
            return 3
        time.sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session",
        type=Path,
        help="已开启双路录像、逐帧匹配和三路监测的 P30W 采集目录",
    )
    parser.add_argument(
        "--strict-60",
        action="store_true",
        help="额外要求三路连续 60 秒通过严格核验；默认检查当前有效数据",
    )
    parser.add_argument(
        "--borrow-gamepad", action="store_true",
        help="本次原地转向或纯平移临时借用 F710 速度控制，动作结束或中断后恢复",
    )
    parser.add_argument("--turn-rate", type=float, metavar="RAD_S", help="5–60 度可选单段角速度 0.05–0.13 rad/s，±60 度另可选 0.18 rad/s")
    parser.add_argument("--settled-angle", nargs="?", const="v1", choices=("v1", "v2"),
                        help="0.18 rad/s 的停稳角回零。v1 仅左转 60 度；显式选 v2 可左转或右转 60 度，各用本方向的两次实测标定")
    cmd = parser.add_mutually_exclusive_group()
    cmd.add_argument("--axis-plan", action="store_true", help="离线打印纯平移计划，不打开设备")
    cmd.add_argument("--axis-summary", type=Path, metavar="场次目录",
                     help="离线复核本场纯平移指令、串轴和 MIT 模式，按方向汇总档位")
    cmd.add_argument("--velocity-sources", action="store_true", help="只读检查各速度候选源")
    cmd.add_argument("--restore-gamepad", action="store_true", help="恢复 F710 速度输入并核对回读")
    cmd.add_argument(
        "--enter-walk", action="store_true", help="从站立进入默认行走组，保存切换回执"
    )
    cmd.add_argument(
        "--run",
        type=lambda name: TURN_ACTION if name == "原地左旋90度" else name,
        choices=(*ACTIONS, TURN_ACTION),
        metavar="动作",
        help="现场执行指定动作并导出",
    )
    cmd.add_argument("--turn-deg", type=float, metavar="相对角度", help="原地转向，左正右负，绝对值 1 至 90 度，可用一位小数")
    cmd.add_argument(
        "--prepare",
        action="store_true",
        help="为已在录的实机场次准备双路录像、配对与门限监测",
    )
    cmd.add_argument("--status", action="store_true", help="只读检查一次本地采集条件")
    cmd.add_argument(
        "--wait-ready", action="store_true", help="只读等待本场开场条件，达标即退出"
    )
    cmd.add_argument(
        "--export", type=Path, metavar="试次目录", help="仅整理已有试次或恢复中断试次"
    )
    args = parser.parse_args(argv)
    if args.settled_angle:
        try:
            validate_settled_angle(args.turn_deg, args.turn_rate,
                                   SETTLED_ANGLE_V2 if args.settled_angle == "v2" else SETTLED_ANGLE_PROFILE)
        except ValueError as exc:
            parser.error(str(exc))
    if args.turn_rate is not None and args.turn_deg is None:
        parser.error("--turn-rate 须与 --turn-deg 配合使用")
    if args.turn_deg is not None:
        try:
            turn_profile(args.turn_deg, args.turn_rate)
            args.run = turn_name(args.turn_deg)
        except ValueError as exc:
            parser.error(str(exc))
    if args.strict_60 and not (
        args.run or args.status or args.enter_walk or args.wait_ready
    ):
        parser.error(
            "--strict-60 请与 --status、--wait-ready、--enter-walk 或 --run 配合使用"
        )
    if args.borrow_gamepad:
        if turn_degrees(args.run) is None and args.run not in AXIS_ACTIONS:
            parser.error("--borrow-gamepad 须与原地闭环转向或纯平移一同指定")
    if args.axis_plan:
        print(json.dumps({name: action_parameters(name) for name in AXIS_ACTIONS},
                         ensure_ascii=False, indent=2))
        return 0
    if args.axis_summary:
        from auto_axis_summary import summarize
        print(json.dumps(summarize(args.axis_summary), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if args.export:
        return export(args.export)
    if not any((args.run, args.status, args.prepare, args.enter_walk, args.wait_ready,
                args.velocity_sources, args.restore_gamepad)):
        print("P30W 原厂动作预览（速度单位 m/s，偏航角速度单位 rad/s）")
        for action, (x, y, yaw) in ACTIONS.items():
            ticks = move_ticks(action)
            print(
                f"  {action:<6} x={x:+.2f}  y={y:+.2f}  yaw={yaw:+.2f}  动作 {ticks} 个周期（{ticks / RATE_HZ:g} 秒）"
            )
        print(f"  {TURN_ACTION}  x=0  y=0  IMU 相对航向目标 +90°，依实测航向回零")
        print("  --turn-deg 角度  左正右负，绝对值 1 至 90 度，可用一位小数，以停稳时 IMU 航向验收")
        print(
            f"纯平移动作前后各发 2 秒零速，其他固定动作前 {PRE_S} 秒、后 {POST_S} 秒。发送频率 {RATE_HZ} Hz。"
        )
        print(
            "使用 --status 检查一次，--wait-ready 等待达标，--run 动作名 执行一段，--export 重试整理。"
        )
        return 0
    session = CLIPS.active_session(args.session)
    if args.velocity_sources:
        from auto_velocity_owner import observe_candidates

        print(json.dumps(observe_candidates(session), ensure_ascii=False, default=str))
        return 0
    if args.prepare:
        from auto_action_prepare import prepare_capture

        result = prepare_capture(session)
        if result["status"] == "already_recording":
            print(f"两路录像和遥测监测已在运行，场次 {session}。")
        else:
            print(f"采集准备完成，场次 {session}。运行 --status 查看开场条件。")
        return 0
    if args.wait_ready:
        return wait_ready(session, strict_60=args.strict_60)
    if args.status:
        try:
            source, gate = ready_source(session, strict_60=args.strict_60)
        except WindowPending as exc:
            wait_option = "--strict-60 --wait-ready" if args.strict_60 else "--wait-ready"
            raise WindowPending(f"{exc} 可用 {wait_option} 只读等待。") from None
        rule = "严格 60 秒" if args.strict_60 else "实时有效"
        print(
            f"采集开场已就绪（{rule}）。场次 {session}，三路遥测源 {source.name}，当前有效窗口 {gate['window_s']:.2f} 秒。"
        )
        return 0

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, terminate)
    # Serialize control across two independent recording sessions for this same device.
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    with (runtime / f"robodog-{DEVICE}-auto.lock").open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("本机已有自动程序正在操作这台 P30W。") from None
        if args.restore_gamepad:
            from auto_velocity_owner import restore_gamepad

            print(json.dumps(restore_gamepad(session), ensure_ascii=False, default=str))
            return 0
        if args.enter_walk:
            from auto_walk_mode import enter_default_walk

            source = choose_source(session, strict_60=args.strict_60)
            with exclusive_trial(session):
                if any(
                    end is None
                    for _, end in CLIPS.TOOLS["action_pairs"](session).values()
                ):
                    raise ValueError("本场另有动作未结束。")
                start = time.monotonic_ns()
                outcome = enter_default_walk(
                    session,
                    lambda: health(
                        session,
                        source,
                        opening=True,
                        after_ns=start,
                        strict_60=args.strict_60,
                    ),
                )
            print(json.dumps(outcome, ensure_ascii=False, default=str))
            return 0
        try:
            lease_option = {"borrow_gamepad": True} if args.borrow_gamepad else {}
            if args.turn_rate is not None:
                lease_option["turn_rate"] = args.turn_rate
            if args.settled_angle:
                lease_option["settled_angle"] = SETTLED_ANGLE_V2 if args.settled_angle == "v2" else True
            trial = run_trial(session, args.run, strict_60=args.strict_60, **lease_option)
        except BaseException as exc:
            partial = getattr(exc, "trial_directory", None)
            if partial:
                with (partial / "导出日志.txt").open("ab") as log:
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-Bu",
                            str(Path(__file__).resolve()),
                            "--export",
                            str(partial),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                print(
                    f"后台已启动中止片段导出。可用 --export {partial} 重试。",
                    file=sys.stderr,
                )
            raise
    return export(trial)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("已中断。", file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        print(f"未完成：{exc}", file=sys.stderr)
        sys.exit(2)
