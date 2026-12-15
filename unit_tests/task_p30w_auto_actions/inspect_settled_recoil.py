#!/usr/bin/env python3
"""Inspect a measured turn offline using the board clock and the independent stop review.

Run with system Python, a trial directory, the synchronized raw/smoothed debug
frames and the F710 ownership journal. Prints a JSON report to stdout.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk as sdk


LEGS = ("FL", "RL", "FR", "RR")
JOINTS = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf", "foot")]
WHEELS = [3, 7, 11, 15]
LEG_AXES = [i for i in range(16) if i not in WHEELS]


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def joints(message, fields):
    if set(message.joint_name) != set(JOINTS) or len(message.joint_name) != len(JOINTS):
        raise ValueError("Unexpected axes in joint message")
    order = [message.joint_name.index(name) for name in JOINTS]
    return np.array([np.asarray(getattr(message, field))[order] for field in fields])


def read_telemetry(paths, reference, end, start_host, end_host):
    from latentos.codec import ImuData, JointStateData, JointCommandMitData

    streams = {"imu": [], "joint_state": [], "joint_command_mit": []}
    for path in paths:
        for _, host, topic, wire in read_rows(path):
            name = topic.split("/")[-1]
            if name not in streams or not start_host <= host <= end_host:
                continue
            payload = bytes.fromhex(wire)
            if name == "imu":
                message = ImuData.decode(payload)
                board, yaw, gyro_z = sdk.decode_imu_heading(payload)
                q = message.quaternion
                roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
                pitch = math.asin(max(-1, min(1, 2*(q.w*q.y-q.z*q.x))))
                rate = (math.sin(roll)*message.angular_velocity.y+math.cos(roll)*gyro_z)/math.cos(pitch)
                values = [yaw, gyro_z, rate, roll, pitch]
            else:
                state = name == "joint_state"
                message = (JointStateData if state else JointCommandMitData).decode(payload)
                board = message.send_time_ns
                fields = ["position", "velocity", "effort"]
                values = joints(message, fields if state else fields + ["stiffness", "damping"])
            if reference - 10000000 <= board <= end + 10000000:
                streams[name].append((board, values))
    result = []
    for rows in streams.values():
        times = np.array([row[0] for row in rows], dtype=np.int64)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("Missing, reordered or duplicate telemetry frames")
        result.append((times, np.asarray([row[1] for row in rows])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("debug_frames", type=Path)
    parser.add_argument("owner_journal", type=Path)
    args = parser.parse_args()
    sdk.load_vendor()
    review_path, = args.trial.glob("停稳独立复核*.json")
    review = json.loads(review_path.read_text())
    session = args.trial.parents[1]
    zero = review["first_zero_echo_board_ns"]
    ref = review["reference_board_ns"]
    settled = review["settled"]
    tail = review["tail_approximately_5s_after_handback"]
    end = tail["end_board_ns"]
    relative_ms = lambda timestamp: float(timestamp - zero) / 1e6
    paths = [session / f for f in review["source_files"]["latentos/imu"]]
    zero_host = review["first_zero_echo_mono_ns"]
    start_host = zero_host + ref - zero - 100000000
    end_host = tail["end_host_ns"] + 100000000
    (ti, imu), (ts, states), (tm, commands) = read_telemetry(paths, ref, end, start_host, end_host)
    heading = np.degrees(np.unwrap(imu[:, 0]))
    ref_index, = np.flatnonzero(ti == ref)
    heading -= heading[ref_index]
    peak = np.flatnonzero((ti >= zero) & (ti <= end))[np.argmax(heading[(ti >= zero) & (ti <= end)])]
    window = (ti >= tail["start_board_ns"]) & (ti <= end)
    tail_median = np.median(heading[window])

    def interval(start, stop):
        output = {}
        # Keep actual observed samples. Per-stream first and last may differ by up to one period.
        for name, clock, data in (("feedback", ts, states), ("mit", tm, commands)):
            select = (clock >= start) & (clock <= stop)
            times = clock[select]
            seconds = (times-times[0])/1e9
            rows = data[select]
            velocity = rows[:, 1, WHEELS]
            right_minus_left = velocity[:, 2:].mean(axis=1) - velocity[:, :2].mean(axis=1)
            leg_spans = np.ptp(rows[:, 0, LEG_AXES], axis=0)
            m = np.argmax(leg_spans)
            moving = abs(velocity) > .05
            section = {"frames": len(times), "first_ms": relative_ms(times[0]), "last_ms": relative_ms(times[-1]),
                       "integrated_wheel_velocity_rad": np.trapz(velocity, seconds, axis=0).tolist(),
                       "mean_right_minus_left_rad_s": np.trapz(right_minus_left, seconds)/(seconds[-1]-seconds[0]),
                       "fraction_right_minus_left_negative": np.mean(right_minus_left < 0),
                       "largest_leg_position_range_rad": leg_spans[m], "largest_leg_joint": JOINTS[LEG_AXES[m]]}
            if name == "feedback":
                section["moving_wheel_samples"] = int(moving.sum())
                section["opposing_feedback_effort_samples"] = int(((velocity*rows[:, 2, WHEELS] < 0) & moving).sum())
            else:
                for i, field in ((1,"velocity"),(2,"effort_ff"),(3,"kp"),(4,"kd")):
                    section[field+"_minmax_all_wheels"] = [np.min(rows[:,i,WHEELS]),np.max(rows[:,i,WHEELS])]
            output[name] = section
        ii = (ti >= start) & (ti <= stop)
        sec = (ti[ii]-ti[ii][0])/1e9
        output["imu"] = {"first_ms": relative_ms(ti[ii][0]),"last_ms": relative_ms(ti[ii][-1]),
                         "quaternion_yaw_change_deg": heading[ii][-1]-heading[ii][0],
                         "integrated_raw_body_z_deg": np.degrees(np.trapz(imu[ii,1],sec)),
                         "integrated_raw_tilt_corrected_rate_deg": np.degrees(np.trapz(imu[ii,2],sec)),
                         "min_body_z_rad_s": min(imu[ii,1]), "min_tilt_corrected_rate_rad_s": min(imu[ii,2]),
                         "max_imu_gap_ms": float(np.diff(ti[ii]).max())/1e6}
        return output

    first_stop = np.flatnonzero((tm >= zero) & (commands[:,1,WHEELS] == 0).all(axis=1) &
                                (commands[:,4,WHEELS] == 5).all(axis=1))[0]
    previous = commands[first_stop-1]
    snapshots = {}
    for name, t in (("first_board_zero", zero), ("four_wheel_brake",tm[first_stop]),
                    ("peak",ti[peak]),("200ms",zero+200000000),("450ms",zero+450000000),
                    ("settled_confirm",settled["end_board_ns"]), ("tail_end",end)):
        i, j, k = (np.abs(clock-t).argmin() for clock in [ti,ts,tm])
        snapshots[name] = {"time_ms": relative_ms(t), "nearest_imu_ms": relative_ms(ti[i]),
                           "nearest_feedback_ms": relative_ms(ts[j]), "nearest_mit_ms": relative_ms(tm[k]),
                           "yaw_deg": heading[i], "body_z_rad_s": imu[i,1], "tilt_corrected_rate_rad_s": imu[i,2],
                           "roll_pitch_deg": np.degrees(imu[i,3:]).tolist(),
                           "wheel_feedback_dq":states[j,1,WHEELS].tolist(), "wheel_mit_dq":commands[k,1,WHEELS].tolist(),
                           "wheel_mit_kd":commands[k,4,WHEELS].tolist()}
    debug = {"raw": [], "smoothed": []}
    for r in read_rows(args.debug_frames):
        if r["source"] in debug and zero-20000000 <= r["board_ns"] <= end:
            debug[r["source"]].append((r["board_ns"],r["yaw"]))
    for name, series in debug.items():
        t, yaw = zip(*series)
        if t[0] >= zero or t[-1] < end-10000000:
            raise ValueError("Velocity debug does not cover the measurement")
        after = [(v,w) for v,w in series if v >= zero]
        debug[name] = {"first_abs_yaw_below_0.001_ms": relative_ms(next(v for v,w in after if abs(w)<.001)),
                       "yaw_immediately_before_zero_rad_s": next(w for v,w in reversed(series) if v<zero),
                       "yaw_minmax_from_zero_rad_s": [min(w for v,w in after),max(w for v,w in after)],
                       "max_board_gap_ms": float(max(np.diff(t)))/1e6}
    enables = [r for r in read_rows(args.owner_journal) if r["event"] == "reply" and
               r.get("command") == "f710_enable" and r["accepted"] and r["completed"]]
    if len(enables) != 1 or not zero_host < enables[0]["host_mono_ns"] < tail["end_host_ns"]:
        raise ValueError("Owner journal does not match the trial")
    arb_paths = [session / f for f in review["source_files"]["latentos/mc/se2_velocity_command"]]
    from latentos.codec import Se2VelocityCommandData
    arbitration = []
    for path in arb_paths:
        for _,host,topic,wire in read_rows(path):
            if topic != "latentos/mc/se2_velocity_command" or not start_host <= host <= end_host:
                continue
            frame = Se2VelocityCommandData.decode(bytes.fromhex(wire))
            if zero <= frame.send_time_ns <= end:
                arbitration.append((frame.send_time_ns,frame.x,frame.y,frame.yaw))
    timestamps = [row[0] for row in arbitration]
    if timestamps[0] != zero or end - timestamps[-1] > 60000000 or min(np.diff(timestamps)) <= 0:
        raise ValueError("Arbitration coverage mismatch")
    result = {"trial": review["trial"], "run_uuid": review["run_uuid"], "zero_board_ns": zero,
              "board_ms_relative_to_first_selected_zero": True, "wheel_order": LEGS,
              "peak_to_tail_median_deg": tail_median-heading[peak], "tail_median_deg": tail_median,
              "tail_span_deg": np.ptp(heading[window]), "wheel_brake_previous_kd":previous[4,WHEELS].tolist(),
              "wheel_brake_previous_dq":previous[1,WHEELS].tolist(),
              "sdk_zero_to_selected_zero_host_ms": review["first_zero_echo_delay_ms"],
              "f710_enable_reply_after_selected_zero_host_ms": (enables[0]["host_mono_ns"]-zero_host)/1e6,
              "arbiter_after_zero": {"samples":len(arbitration),"nonzero_xyz_frames":sum(any(row[1:]) for row in arbitration),
                                      "max_gap_ms":float(max(np.diff(timestamps)))/1e6,"last_ms":relative_ms(timestamps[-1])},
              "debug_commands":debug,"snapshots":snapshots,
              "telemetry_max_board_gap_ms_reference_through_tail":{
                  name: float(max(np.diff(clock)))/1e6 for name,clock in (("imu",ti),("mit",tm),("state",ts))},
              "peak_to_first_settled_window_end":interval(ti[peak],settled["end_board_ns"]),
              "peak_to_tail_end":interval(ti[peak],end),
              "scope":"Board-timed sensor and command observations. Integrated dq is wheel shaft rotation in rad. "
                      "No force plates, ground contact, slip or external chassis pose measurements.",
              "input_sha256":{str(path.relative_to(session)):hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in [review_path,*paths,*arb_paths,args.debug_frames,args.owner_journal]}}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
