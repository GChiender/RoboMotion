"""Audit five recorded P30W brake windows from native IMU data. Opens no robot connection."""
import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_data import _motion_codec
from auto_action_sdk import decode_imu_heading, load_vendor
from auto_turn_tail import _shard_rows, measure_settled_tail
from capture import SE2

NS = 1_000_000_000
MS = 1_000_000
TRIALS = ("原地左转60度_002", "原地左转60度_003", "原地右转60度_001", "原地右转60度_002", "原地左转60度_004")


def read_imu(source, lo, hi, files):
    from latentos.codec import ImuData

    rows = []
    for host, wire in _shard_rows(source, "latentos/imu", lo, hi, files):
        board, yaw, wz = decode_imu_heading(wire)
        msg = ImuData.decode(wire)
        q = msg.quaternion
        norm = sum(v*v for v in (q.x, q.y, q.z, q.w))
        roll = math.atan2(2*(q.w*q.x + q.y*q.z), norm - 2*(q.x*q.x + q.y*q.y))
        pitch = math.asin(max(-1., min(1., 2*(q.w*q.y - q.z*q.x) / norm)))
        rows.append((board, host, yaw, msg.angular_velocity.x, msg.angular_velocity.y, wz, roll, pitch))
    if any(a[0] >= b[0] or a[1] > b[1] for a,b in zip(rows, rows[1:])):
        raise ValueError("Invalid IMU timestamp order")
    return rows


def clock_gaps(rows):
    gaps = [(b[0], (b[0]-a[0])/MS, (b[1]-a[1])/MS) for a,b in zip(rows, rows[1:])]
    return dict(max_board_gap_ms=max(g[1] for g in gaps), max_rx_gap_ms=max(g[2] for g in gaps),
                gaps=[dict(after_board_ns=b, board_gap_ms=db, rx_gap_ms=dh)
                      for b,db,dh in gaps if db > 10 or dh > 20])


def summarize_window(rows, board, cut, duration_ms, bias, direction):
    # End on the actual native packet and interpolate only at the exact left boundary.
    left = cut - duration_ms * MS
    j = bisect.bisect_right(board, left) - 1
    stop = bisect.bisect_left(board, cut)
    assert j >= 0 and stop < len(board) and board[stop] == cut
    segment = rows[j:stop+1]
    gaps = clock_gaps(segment)
    def signals(row):
        _, _, yaw, x, y, z, roll, pitch = row
        x -= bias[0]
        y -= bias[1]
        z -= bias[2]
        euler_rate = (y*math.sin(roll) + z*math.cos(roll)) / math.cos(pitch)
        return [z, euler_rate, x, y, math.degrees(roll), math.degrees(pitch),
                math.remainder(yaw-segment[-1][2], math.tau)]
    values = [signals(row) for row in segment]
    fraction = (left-segment[0][0])/(segment[1][0]-segment[0][0])
    values[0] = [a+fraction*(b-a) for a,b in zip(values[0],values[1])]
    ts = [left, *(r[0] for r in segment[1:])]
    def weighted(values):
        return sum((b-a)*(p+q)/2 for a,b,p,q in zip(ts, ts[1:], values, values[1:]))/(cut-left)
    def level(seq):
        avg = weighted(seq)
        return dict(start=seq[0], end=seq[-1], mean=avg,
                    std=math.sqrt(max(0., weighted([(v-avg)**2 for v in seq]))),
                    min=min(seq), max=max(seq))
    z, yaw_rate, wx, wy, roll, pitch, yaw = map(list, zip(*values))
    signed = [v*direction for v in z]
    return dict(start_board_ns=left, end_board_ns=cut, native_samples=sum(board[i]>=left for i in range(j, stop+1)),
                clock=gaps, body_z_rad_s=level(z), horizontal_yaw_rate_rad_s=level(yaw_rate),
                quaternion_yaw_secant_rad_s=-yaw[0]*1000/duration_ms,
                body_x_rad_s=level(wx), body_y_rad_s=level(wy), roll_deg=level(roll), pitch_deg=level(pitch),
                end_position_in_directional_z_range=(signed[-1]-min(signed))/(max(signed)-min(signed))
                if max(signed)>min(signed) else None)


def audit_trial(session, name, files):
    trial = session / "自动补录" / name
    target = 60 if "左" in name else -60
    held_out = name == "原地左转60度_004"
    meta = json.loads((trial/"trial.json").read_text())
    events = list(map(json.loads, (trial/"commands.jsonl").read_text().splitlines()))
    ref, = (e for e in events if e["event"] == "turn_reference")
    moves = [e for e in events if e["event"] == "sent" and e.get("phase") == "move"]
    stop = next(e for e in events if e["event"] == "sent" and e["seq"] > moves[-1]["seq"])
    assert (stop["phase"] == "abort") == held_out and (stop["x"],stop["y"],stop["yaw"]) == (0,0,0)
    attempt, = (e for e in events if e["event"] == "send_attempt" and e["seq"] == stop["seq"])
    control = next(e for e in reversed(events) if e["event"] == "turn_imu" and e["host_mono_ns"] <= attempt["host_mono_ns"])
    baseline = [e["board_ns"] for e in events if e["event"] == "turn_imu" and e["stage"] == "pre"]
    lo = min(e["host_mono_ns"] for e in events) - NS//4
    hi = meta["end_ns"] + 5*NS + NS//10
    source = session/meta["source"]
    native = read_imu(source, lo, hi, files)
    board = [r[0] for r in native]
    def exact(b):
        k = bisect.bisect_left(board, b)
        assert board[k] == b
        return native[k]
    bias = [statistics.mean(exact(b)[axis] for b in baseline) for axis in (3,4,5)]
    assert abs(bias[2]-ref["gyro_bias_rad_s"]) < 1e-12
    reference = exact(ref["board_ns"])[2]
    assert abs(math.remainder(reference-ref["yaw_rad"], math.tau)) < 1e-7
    def angle(r):
        return math.degrees(math.remainder(r[2]-reference, math.tau))
    sdk_row = exact(control["board_ns"])
    assert abs(angle(sdk_row)-control["measured_yaw_deg"]) < 1e-5
    latest_rx = max((r for r in native if r[1]<=attempt["host_mono_ns"]), key=lambda r:r[0])
    strict = measure_settled_tail(trial, meta, target)
    diagnostic = {}
    if held_out:
        previous = trial/"独立复核_停稳窗.json"
        evidence = json.loads(previous.read_text())
        assert strict["status"] == "unavailable" and strict["reason"] == "imu_clock_discontinuity"
        assert evidence["run_uuid"] == meta["run_uuid"]
        cut_row = latest_rx
        packets = [(h, _motion_codec().decode(w)) for h,w in _shard_rows(
            session, SE2, attempt["host_mono_ns"]-NS//5, stop["host_mono_ns"]+NS//5, files)]
        echoes = [msg.send_time_ns for (_,prev),(host,msg) in zip(packets,packets[1:])
                  if host >= attempt["host_mono_ns"] and (msg.x,msg.y,msg.yaw) == (0,0,0)
                  and (prev.x,prev.y) == (0,0) and abs(prev.yaw-.18) < 1e-6]
        zero_board, = echoes
        deadline = meta["end_ns"] + 5*NS
        assert native[-1][1] > deadline
        tail = next(row[0] for row in reversed(native) if row[1] <= deadline)
        assert zero_board == evidence["zero_arbiter"]["first_arb_zero_board_ns"]
        assert tail == evidence["raw_scope"]["shared_window_end_board_ns"]
        other = read_imu(session, attempt["host_mono_ns"]-NS, stop["host_mono_ns"]+NS//10, files)
        match = max((r for r in other if r[1]<=attempt["host_mono_ns"]), key=lambda r:r[0])
        assert match[0] == cut_row[0] and match[2:] == cut_row[2:]
        before = bisect.bisect_right([r[0] for r in other], cut_row[0]-500*MS)-1
        diagnostic = dict(second_recorder_at_sdk_attempt_age_ms=(attempt["host_mono_ns"]-match[1])/MS,
                          second_recorder_clock_last_500_ms=clock_gaps([r for r in other[before:] if r[0]<=cut_row[0]]),
                          full_reference_to_endpoint_clock=clock_gaps([r for r in native if ref["board_ns"]<=r[0]<=tail]),
                          corroboration=str(previous.relative_to(session)),
                          ground_truth_contact_phase_available=False)
        files.append(previous)
    else:
        assert strict["status"] == "observed" and strict["sdk_decision"]["board_ns"] == sdk_row[0]
        cut_row = sdk_row
        zero_board = strict["zero_echo_board_ns"]
        tail = strict["window"]["end_board_ns"]
    first = bisect.bisect_left(board,tail-500*MS)
    end = bisect.bisect_left(board,tail)
    assert board[end] == tail
    tail_yaw = statistics.median(angle(r) for r in native[first:end+1])
    if not held_out:
        assert abs(tail_yaw-strict["measured_yaw_deg"]) < 1e-5
    zero_imu = native[bisect.bisect_right(board,zero_board)-1]
    result = dict(name=name, run_uuid=meta["run_uuid"], recorded_action_status=meta["execution_status"],
                  origin_reference_board_ns=ref["board_ns"], baseline_native_sdk_frames=len(baseline),
                  body_gyro_bias_rad_s=bias, sdk_zero_phase=stop["phase"], sdk_attempt_mono_ns=attempt["host_mono_ns"],
                  sdk_decision_angle_deg=None if held_out else angle(sdk_row),
                  last_sdk_imu=dict(board_ns=sdk_row[0], yaw_deg=angle(sdk_row),
                                    receive_to_zero_attempt_ms=(attempt["host_mono_ns"]-control["receive_mono_ns"])/MS),
                  anchor_kind="latest_native_received_before_abort_attempt" if held_out else "sdk_decision_exact_native",
                  anchor_board_ns=cut_row[0], anchor_yaw_deg=angle(cut_row),
                  latest_native_before_sdk_attempt=dict(board_ns=latest_rx[0], yaw_deg=angle(latest_rx),
                                                         age_ms=(attempt["host_mono_ns"]-latest_rx[1])/MS),
                  board_zero_ns=zero_board, yaw_at_last_native_at_or_before_board_zero_deg=angle(zero_imu),
                  sdk_anchor_windows={str(ms):summarize_window(native,board,cut_row[0],ms,bias,target/60)
                                      for ms in (50,100,250,500)},
                  board_zero_preceding_window_500ms=summarize_window(native,board,zero_imu[0],500,bias,target/60),
                  settled_window=summarize_window(native,board,tail,500,bias,target/60),
                  settled_median_deg=tail_yaw, directional_anchor_minus_settled_deg=(angle(cut_row)-tail_yaw)*target/60,
                  strict_tail_status=strict["status"], strict_tail_reason=strict.get("reason"), **diagnostic)
    files.extend((trial/"trial.json", trial/"commands.jsonl"))
    if not held_out:
        files.extend(session/n for n in strict["source_files"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    session = args.session.resolve()
    load_vendor()
    files = []
    trials = [audit_trial(session,name,files) for name in TRIALS]
    source_hashes = {str(q.relative_to(session)): hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(set(files))}
    result = dict(session=str(session), method="Fixed board-time pre-anchored windows, native packet endpoint; "
                  "linear interpolation at left boundary; trapezoidal time-weighted mean and standard deviation. "
                  "Body x/y/z biases use the exact stationary SDK pre-phase sample timestamps. "
                  "ZYX horizontal heading rate = (wy*sin(roll) + wz*cos(roll))/cos(pitch) after body-axis bias removal. "
                  "No contact sensor or gait-phase truth is assumed. Left 004 is a fault-triggered zero with a recorder-only proxy.",
                  trials=trials, source_sha256=source_hashes)
    encoded = json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded,end="")


if __name__ == "__main__":
    main()
