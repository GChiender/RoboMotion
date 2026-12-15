"""Recheck the indexed pure-yaw stops against the measured +0.18 SDK trial, offline.

Usage: /usr/bin/python3 inspect_manual_turn_stops.py [--index PATH] [--session PATH]
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from inspect_settled_recoil import JOINTS, WHEELS, read_rows, sdk
from auto_action_data import _first_host

NS = 1_000_000_000
WINDOW = NS // 2
INDEX = Path(__file__).with_name("measured-turn-stop-coast.json")
ZERO = (0., 0., 0.)


@lru_cache(maxsize=128)
def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shards(files, lower_host, upper_host):
    first = max(0, bisect_right(files, lower_host, key=_first_host) - 1)
    last = bisect_right(files, upper_host, key=_first_host)
    return files[first:last]


def selected(paths, zero):
    from latentos.codec import Se2VelocityCommandData
    rows = []
    for path in paths:
        for _, host, name, payload in read_rows(path):
            if name == sdk.SELECTED:
                msg = Se2VelocityCommandData.decode(bytes.fromhex(payload))
                if abs(msg.send_time_ns - zero) <= 16*NS:
                    rows.append((msg.send_time_ns, host, (msg.x, msg.y, msg.yaw)))
    if not all(a[0] < b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("selected command timestamps out of order")
    index, = (i for i, row in enumerate(rows) if row[0] == zero)
    if rows[index][2] != ZERO or not index or rows[index-1][2][2] == 0.:
        raise ValueError("catalog zero is not a measured turn release")
    return rows, index


@lru_cache
def wheel_indices(names):
    if set(names) != set(JOINTS) or len(names) != 16:
        raise ValueError("unexpected joint set")
    return [names.index(JOINTS[i]) for i in WHEELS]


def telemetry(paths, host_zero, lower, upper, zero):
    from latentos.codec import JointStateData, JointCommandMitData
    imu = []
    motors = {"joint_state": [], "joint_command_mit": []}
    for path in paths:
        for _, host, name, payload in read_rows(path):
            if not lower - 250_000_000 <= host - host_zero <= upper + 250_000_000:
                continue
            topic = name.rsplit("/", 1)[-1]
            if topic == "imu":
                board, yaw, gyro = sdk.decode_imu_heading(bytes.fromhex(payload))
                if lower <= board - zero <= upper:
                    imu.append((board-zero, host-host_zero, yaw, gyro))
            elif topic in motors:
                msg = (JointStateData if topic == "joint_state" else JointCommandMitData).decode(bytes.fromhex(payload))
                if lower <= msg.send_time_ns-zero <= upper:
                    order = wheel_indices(tuple(msg.joint_name))
                    v = [msg.velocity[i] for i in order]
                    kd = [msg.damping[i] for i in order] if topic == "joint_command_mit" else []
                    motors[topic].append([msg.send_time_ns-zero, *v, *kd])
    arrays = [np.asarray(r) for r in (imu, motors["joint_state"], motors["joint_command_mit"])]
    if any(a.ndim != 2 or len(a) < 2 or np.any(np.diff(a[:, 0]) <= 0) for a in arrays):
        raise ValueError("missing, duplicated or reordered native data")
    return arrays


def quiet_window(imu, end, relative_yaw, bias):
    """Bracket the exact 500 ms boundary on the board clock, including raw receive gaps."""
    times, hosts, _, rates = imu.T
    start = end - WINDOW
    left = np.searchsorted(times, start, side="right") - 1
    right = np.searchsorted(times, end, side="left")
    if left < 0 or right >= len(times):
        return None
    section = slice(left, right+1)
    if (np.max(np.diff(times[section])) > 10_000_000
            or np.min(np.diff(hosts[section])) < 0 or np.max(np.diff(hosts[section])) > 20_000_000):
        return None
    interior = (times[section] > start) & (times[section] < end)
    yaw = np.r_[np.interp(start, times, relative_yaw), relative_yaw[section][interior],
                np.interp(end, times, relative_yaw)]
    gyro = np.r_[np.interp(start, times, rates), rates[section][interior], np.interp(end, times, rates)]
    span = float(np.ptp(yaw))
    peak_rate = float(np.max(np.abs(gyro-bias)))
    if span > .5 or peak_rate > math.radians(2):
        return None
    actual = (times[section] >= start) & (times[section] <= end)
    return dict(end_ms=end/1e6, imu_samples=int(actual.sum()),
                median_deg=float(np.median(relative_yaw[section][actual])), end_deg=float(yaw[-1]),
                span_deg=span, max_abs_corrected_gyro_rad_s=peak_rate)


def evaluate(session, label, zero, catalog_paths, tele_files):
    paths = [session/p for p in catalog_paths]
    rows, k = selected(paths, zero)
    t, host_zero, _ = rows[k]
    start = k - 1
    while start and rows[start-1][2][:2] == (0., 0.) and rows[start-1][2][2] != 0.:
        start -= 1
    first_cmd = rows[start][0]
    drive_duration = (zero-first_cmd)/NS
    pre = rows[max(0, bisect_right([r[0] for r in rows], zero-WINDOW)-1):k]
    max_pre_gap = max(b[0]-a[0] for a,b in zip(pre, pre[1:]+[rows[k]]))
    covers = pre[0][0] <= zero-WINDOW and max_pre_gap <= 90_000_000
    rates = [r[2][2] for r in pre]
    left_drive = covers and all(r[2][:2] == (0.,0.) and r[2][2] > 0 for r in pre)
    exact = left_drive and all(abs(r-.18) <= 1e-6 for r in rates)
    near = left_drive and all(.17 <= r <= .19 for r in rates)
    post = []
    for row in rows[k:]:
        if row[2] != ZERO or (post and row[0] - post[-1][0] > 90_000_000):
            break
        post.append(row)
        if row[0] >= zero + 2_100_000_000:
            break
    lo, hi = first_cmd-zero-3*NS, min(2_100_000_000, post[-1][0]-zero)
    raw_paths = shards(tele_files, host_zero+lo-250_000_000, host_zero+hi+250_000_000)
    imu, state, mit = telemetry(raw_paths, host_zero, lo, hi, zero)
    times = imu[:,0]
    heading = np.degrees(np.unwrap(imu[:,2]))
    heading -= np.interp(0, times, heading)
    # Estimate gyro bias only in a pre-drive interval already quiet on the raw, uncorrected IMU.
    bias = None
    for end in reversed(times[(times <= first_cmd-zero) & (times >= lo+WINDOW)][::5]):
        window = quiet_window(imu, end, heading, 0.)
        if window:
            bias = float(np.median(imu[(times >= end-WINDOW) & (times <= end), 3]))
            break
    first_quiet = fixed = None
    if bias is not None:
        for end in times[(times >= NS) & (times <= hi)]:
            first_quiet = quiet_window(imu, end, heading, bias)
            if first_quiet:
                break
        if hi >= 2*NS:
            fixed = quiet_window(imu, 2*NS, heading, bias)
    arrival = (times > 0) & (times <= (first_quiet["end_ms"]*1e6 if first_quiet else hi))
    z = np.searchsorted(mit[:,0], 0, side="right")-1
    brake = np.all(mit[:,1:5] == 0., axis=1) & np.all(mit[:,5:9] == 5., axis=1)
    transitions = np.flatnonzero(brake[1:] & ~brake[:-1])+1
    at = next((int(i) for i in transitions if mit[i,0] >= -WINDOW and np.all(brake[i:]) ), None)
    s = np.searchsorted(state[:,0], 0, side="right")-1
    if z < 0 or s < 0 or not times[0] < 0 < times[-1]:
        raise ValueError("sensor releases are outside the measured interval")
    limits = (0., first_quiet["end_ms"]*1e6 if first_quiet else hi)
    gaps = {}
    for name, data in [("imu",imu), ("joint_feedback", state), ("mit",mit)]:
        tt = data[:,0]; a = max(0,np.searchsorted(tt,limits[0])-1); b = min(len(tt),np.searchsorted(tt,limits[1])+1)
        gaps[name]=float(np.max(np.diff(tt[a:b]))/1e6)
    # Integrate the common first 500 ms of feedback with exact window endpoints.
    # Units are wheel-shaft radians; contact/slip cannot be recovered from these alone.
    stop = min(WINDOW, hi, state[-1, 0])
    inside = (state[:,0] > 0) & (state[:,0] < stop)
    shaft_time = np.r_[0., state[inside,0], stop]
    shaft_rotation = [float(np.trapz(np.interp(shaft_time,state[:,0],state[:,axis]),shaft_time/NS))
                      for axis in range(1,5)]
    brake_feedback = None
    if at is not None:
        brake_feedback = [float(np.interp(mit[at,0],state[:,0],state[:,axis])) for axis in range(1,5)]
    first_still_status = "verified" if first_quiet else (
        "zero_coverage_shorter_than_one_second" if hi < NS else
        "missing_quiet_pre_drive_baseline" if bias is None else "no_quiet_interval_within_observed_zero")
    fixed_status = "verified" if fixed else (
        "zero_coverage_shorter_than_two_seconds" if hi < 2*NS else
        "missing_quiet_pre_drive_baseline" if bias is None else "fixed_window_failed_imu_quality_or_quietness")
    released_rates = float(np.interp(0,times,imu[:,3]))
    return dict(label=label, zero_board_ns=zero, source_sha256={str(p.relative_to(session)):file_hash(p) for p in [*paths,*raw_paths]},
                left_018_match=("same" if exact else "near" if near else "different"),
                pure_yaw_s_before_zero=drive_duration, preceding_500ms_selected_yaw_range_rad_s=[min(rates), max(rates)],
                last_selected_yaw_rad_s=rows[k-1][2][2], preceding_500ms_covered=covers,
                raw_gyro_z_at_zero_rad_s=released_rates, pre_drive_quiet_bias_rad_s=bias,
                corrected_gyro_z_at_zero_rad_s=(released_rates-bias if bias is not None else None),
                uninterrupted_zero_frames=len(post), uninterrupted_zero_through_ms=(post[-1][0]-t)/1e6,
                max_arbiter_gap_ms=max((b[0]-a[0] for a,b in zip(post,post[1:])),default=0)/1e6,
                max_board_gaps_before_quiet_ms=gaps, first_quiet_after_1s=first_quiet, fixed_1500_to_2000ms=fixed,
                first_quiet_status=first_still_status, fixed_window_status=fixed_status,
                yaw_extrema_zero_to_first_quiet_deg=[float(min(0, min(heading[arrival]))), float(max(0,max(heading[arrival])))],
                wheel_mit_hold_before_zero_ms=float(mit[z,0]/1e6), wheel_mit_dq_before_zero=mit[z,1:5].tolist(),
                wheel_mit_kd_before_zero=mit[z,5:9].tolist(),
                four_wheel_dq_zero_kd5_transition_ms=float(mit[at,0]/1e6) if at is not None else None,
                wheel_feedback_dq_at_brake_rad_s=brake_feedback,
                wheel_feedback_integral_window_ms=[0.,stop/1e6],
                wheel_feedback_integral_rad=shaft_rotation,
                wheel_feedback_hold_before_zero_ms=float(state[s,0]/1e6), wheel_feedback_dq_before_zero=state[s,1:5].tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--session", type=Path)
    args=parser.parse_args()
    sdk.load_vendor()
    catalog=json.loads(args.index.read_text())
    session=args.session or Path(catalog["session"])
    files=sorted((session/"定向遥测实录/raw").glob("*.jsonl.gz"))
    rows=[evaluate(session, r["label"], r["zero_board_ns"], catalog["source_paths"][r["label"]]["selected_se2"], files)
          for r in catalog["rows"]]
    trial=session/"自动补录/原地左转60度_002"
    ref=json.loads((trial/"停稳独立复核_0.18.json").read_text())
    baseline=evaluate(session,trial.name,ref["first_zero_echo_board_ns"],ref["source_files"][sdk.SELECTED],files)
    out=dict(session=str(session), index_sha256=file_hash(args.index), wheel_order=["FL","RL","FR","RR"],
             basis="Each angle is signed IMU heading relative to first board-arbitrated exact zero. Window must have >=1s witnessed zero, 500ms heading span <=0.5deg and gyro within 2deg/s after a quiet pre-drive bias. Stop analysis ends at next nonzero, >90ms arbitration gap or 2.1s. Fixed-window median is comparable only where 1.5–2.0s is observed and quiet.",
             scope="Nine separately indexed stop events; two have manual left/right labels and seven have unverified input source. Reference is the +60 SDK measurement. Pure yaw classification concerns commanded planar components only.",
             proximity="Match compares complete final 500ms of pure left yaw, including value held at start. Same means +0.18 +/-1e-6, near is +0.17 to +0.19 inclusive. Physical grip/contact and direction of translation are unobserved.",
             included=len(rows), independent_exact_matches=sum(r["left_018_match"]=="same" for r in rows),
             independent_near_matches=sum(r["left_018_match"]=="near" for r in rows), reference=baseline, events=rows)
    print(json.dumps(out, ensure_ascii=False,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
