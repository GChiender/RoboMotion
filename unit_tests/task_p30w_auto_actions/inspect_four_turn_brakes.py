"""Measure wheel command/feedback at the actual SDK decision for four recorded ±60° turns."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from inspect_settled_recoil import LEGS, WHEELS, read_telemetry, sdk
from inspect_manual_turn_stops import file_hash
from auto_turn_tail import MS, NS, _check_capture_events, measure_settled_tail


WINDOW = NS // 2
TRIALS = ("原地左转60度_002", "原地左转60度_003", "原地右转60度_001", "原地右转60度_002")


def sustained_edge(times, mask, zero, echo):
    """Return the start of the final contiguous brake plateau through zero+500 ms."""
    at = int(np.searchsorted(times, zero, side="right")) - 1
    end = int(np.searchsorted(times, zero + WINDOW))
    if at < 0 or end >= len(times) or times[0] > zero - WINDOW:
        raise ValueError("MIT timestamps do not bracket the observation window")
    out = dict(braking_at_decision=bool(mask[at]), last_examined_board_ns=int(times[end]),
               since_decision_board_ms=None, since_arbiter_zero_board_ms=None)
    if not mask[end]:
        return dict(out, status="no_sustained_brake_at_window_end")
    previous = np.flatnonzero(~mask[:end+1])
    if not len(previous) or int(times[previous[-1]+1]) <= zero:
        return dict(out, status="already_in_sustained_brake_at_decision")
    last_other = int(previous[-1])
    start = last_other + 1
    out.update(status="observed_transition", first_sustained_brake_board_ns=int(times[start]),
               preceding_other_mode_board_ns=int(times[last_other]),
               packet_gap_ms=float(times[start]-times[last_other])/MS,
               since_decision_board_ms=float(times[start]-zero)/MS,
               since_arbiter_zero_board_ms=float(times[start]-echo)/MS,
               consecutive_brake_frames=end-start+1)
    return out


def feedback_at(t, velocities, board_ns):
    # Subtract integer epoch timestamps before conversion to float.
    x = t - board_ns
    if x[0] > 0 or x[-1] < 0:
        raise ValueError("feedback interpolation requested outside recorded range")
    return np.asarray([np.interp(0, x, axis) for axis in velocities.T])


def positions_integrated(t, velocities, zero):
    at = (t > zero) & (t < zero + WINDOW)
    dt_s = np.r_[0, t[at]-zero, WINDOW]/NS
    samples = np.vstack((feedback_at(t, velocities, zero), velocities[at],
                         feedback_at(t, velocities, zero + WINDOW)))
    return np.trapz(samples, dt_s, axis=0).tolist()


def wheel_command(values):
    return dict(zip(("q_rad", "dq_rad_s", "feedforward_torque_Nm", "kp_Nm_per_rad",
                     "kd_Nm_s_per_rad"), values.tolist()))


def inspect(session, name):
    trial = session/"自动补录"/name
    meta = json.loads((trial/"trial.json").read_text())
    target = meta["target"]["relative_yaw_deg"]
    if abs(target) != 60 or meta["schedule"]["requested_turn_rate_rad_s"] != .18:
        raise ValueError("trial is outside the ±60°, single 0.18 rad/s scope")
    tail = measure_settled_tail(trial, meta, target)
    if tail["status"] != "observed" or not tail["sdk_decision"] or tail["run_uuid"] != meta["run_uuid"]:
        raise ValueError(f"missing exact SDK decision or verified native IMU tail in {name}")
    decision = tail["sdk_decision"]
    zero, host = decision["board_ns"], tail["sdk_zero_host_ns"]
    echo = tail["zero_echo_board_ns"]
    raw_path = trial/"data/raw.jsonl.gz"
    source = session/meta["source"]
    topics = {"latentos/imu", "latentos/joint_state", "latentos/joint_command_mit"}
    _check_capture_events(source, topics, host-WINDOW-30*MS, host+WINDOW+30*MS)
    (ti, imu), (ts, state), (tm, mit) = read_telemetry(
        [raw_path], zero-WINDOW, zero+WINDOW+20*MS, host-WINDOW-150*MS, host+WINDOW+150*MS)
    gaps = {}
    for name_, clock in (("imu", ti), ("joint_state", ts), ("joint_command_mit", tm)):
        if clock[0] > zero-WINDOW or clock[-1] < zero+WINDOW:
            raise ValueError(f"{name}/{name_}: incomplete 1s window")
        gaps[name_] = float(np.diff(clock).max()) / MS
        if gaps[name_] > 10:
            raise ValueError(f"{name}/{name_}: gap exceeds 10 ms")
    at_imu, = np.flatnonzero(ti == zero)
    if abs(imu[at_imu, 1]-decision["gyro_rad_s"]) > 1e-6:
        raise ValueError("decision gyro does not match the sealed raw packet")
    joint, cmd = (int(np.searchsorted(t, zero, side="right"))-1 for t in (ts, tm))
    speeds = state[:, 1, :][:, WHEELS]
    commands = mit[:, :, WHEELS]
    if not np.all(np.isfinite(speeds)) or not np.all(np.isfinite(commands)):
        raise ValueError("wheel record contains a non-finite value")
    # q is immaterial with Kp=0. A stopped setpoint by itself can occur during normal gait.
    braking = ((commands[:,1] == 0) & (commands[:,2] == 0)
               & (commands[:,3] == 0) & (commands[:,4] == 5))
    wheels = [sustained_edge(tm, b, zero, echo) for b in braking.T]
    for edge, name_ in zip(wheels, LEGS):
        edge["wheel"] = name_
    combined = sustained_edge(tm, np.all(braking, axis=1), zero, echo)
    if combined["status"] == "observed_transition":
        tt = combined["first_sustained_brake_board_ns"]
        ix = int(np.searchsorted(tm, tt))
        combined.update(mit_just_before=wheel_command(commands[ix-1]), mit_at=wheel_command(commands[ix]),
                        interpolated_feedback_at_brake_dq_rad_s=feedback_at(ts, speeds, tt).tolist())
    journal = [json.loads(line) for line in (trial/"commands.jsonl").read_text().splitlines()]
    control_imu, = [r for r in journal if r["event"] == "turn_imu" and r["board_ns"] == zero]
    if abs(control_imu["measured_yaw_deg"]-decision["yaw_deg"]) > 1e-8:
        raise ValueError("SDK and native decision yaw differ")
    files = [session/"markers.jsonl", trial/"trial.json", trial/"commands.jsonl", raw_path,
             *(session/path for path in tail["source_files"])]
    for location in (source, session):
        files += [p for p in (location/"session.json",location/"events.jsonl",location/"tunnel.jsonl") if p.exists()]
    direction = math.copysign(1., target)
    return dict(
        trial=name, run_uuid=meta["run_uuid"], capture_id=meta["capture_id"], target_deg=target,
        decision_imu_board_ns=zero, decision_imu_receive_mono_ns=control_imu["receive_mono_ns"],
        decision_imu_controller_log_mono_ns=control_imu["host_mono_ns"], first_sdk_zero_sent_mono_ns=host,
        first_arbiter_zero_board_ns=echo, first_arbiter_zero_receive_mono_ns=tail["zero_echo_host_ns"],
        decision_to_arbiter_zero_board_ms=(echo-zero)/MS,
        sdk_sent_to_arbiter_zero_receive_host_ms=(tail["zero_echo_host_ns"]-host)/MS,
        feedback_asof=dict(sample_board_ns=int(ts[joint]), next_sample_board_ns=int(ts[joint+1]),
                           age_ms=float(zero-ts[joint])/MS, dq_rad_s=speeds[joint].tolist()),
        feedback_interpolated_at_decision_dq_rad_s=feedback_at(ts,speeds,zero).tolist(),
        mit_asof=dict(sample_board_ns=int(tm[cmd]), next_sample_board_ns=int(tm[cmd+1]),
                      age_ms=float(zero-tm[cmd])/MS, braking_by_wheel=braking[cmd].tolist(),
                      **wheel_command(commands[cmd])),
        brake_switch_by_wheel=wheels, all_wheels_brake_switch=combined,
        integration_start_board_ns=zero, integration_end_board_ns=zero+WINDOW,
        wheel_feedback_integral_rad=positions_integrated(ts, speeds, zero),
        native_maximum_board_gap_ms=gaps, imu_decision_yaw_deg=decision["yaw_deg"],
        imu_decision_corrected_gyro_z_rad_s=decision["corrected_gyro_rad_s"],
        imu_peak_after_arbiter_zero_deg=tail["peak_yaw_deg"], imu_peak_board_ns=tail["peak_board_ns"],
        imu_tail_median_deg=tail["measured_yaw_deg"], imu_tail_window=tail["window"],
        yaw_tail_minus_decision_deg=decision["settled_minus_release_deg"],
        net_loss_in_command_direction_deg=-direction*decision["settled_minus_release_deg"],
        source_sha256={str(p.relative_to(session)):file_hash(p) for p in dict.fromkeys(files)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    sdk.load_vendor()
    result = dict(wheel_order=list(LEGS), session=str(session), schema_version=1,
                  reference="SDK 发出首条零速前实际采用的 IMU 样本板时。反馈与 MIT 快照各用该时刻以前最近一帧；另给双边插值反馈。",
                  brake="同一轮 MIT 目标速度0、前馈力矩0、Kp=0、Kd=5。逐轮及四轮同时取持续覆盖决策后500ms边界的最终制动段。"
                        "已制动的轮子保留 already 状态，不制造延迟；短暂进入又退出者取末次持续进入。"
                        "延迟是板端 MIT 指令首次观察时刻减去指定板时，物理制动力起效时刻未直接测量。",
                  integration="板时起止精确为 SDK 决策至 +0.5s。端点线性插值，原生反馈速度梯形积分，结果是各轮轴相对转动弧度。",
                  loss="net_loss_in_command_direction_deg 为决策角到独立停稳窗中位数在指令方向上的损失，左右回摆均为正。",
                  script_sha256=file_hash(Path(__file__)), trials=[inspect(session,name) for name in TRIALS])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
