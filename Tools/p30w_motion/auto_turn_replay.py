"""Independently recover signed turn angle between the two actual IMU samples used online."""

import gzip
import json
import math
import struct
import zlib

from auto_action_drive import SCHEDULER_LIMIT_NS
from auto_action_sdk import decode_imu_heading, load_vendor
from auto_action_turn import (
    FINE_IMU_MAX_AGE_NS, FINE_RELEASE_POLL_NS, SETTLED_ANGLE_PROFILES, SETTLED_ANGLE_V2, STILL_RATE,
    TARGET_DEG, recorded_turn_rates, settled_calibration_runs, settling_limits, turn_profile,
    v2_release_window, validate_settled_angle,
)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _baseline_bias(result, journal_path):
    if "gyro_bias_rad_s" in result:
        return result["gyro_bias_rad_s"], "controller_baseline"
    # Older controllers logged the exact baseline bias beside the reference IMU timestamp.
    if journal_path is not None:
        try:
            with journal_path.open() as f:
                references = [
                    row for row in map(json.loads, f)
                    if row.get("event") == "turn_reference"
                    and row.get("board_ns") == result["first_imu_board_ns"]
                ]
            if len(references) == 1:
                return references[0].get("gyro_bias_rad_s"), "turn_reference"
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return None, None


def _release_event(journal_path, result, *, right_v2=False):
    """Link the calibrated release to the first successful post-zero SDK send."""
    if journal_path is None:
        return None
    try:
        with journal_path.open() as stream:
            events = [json.loads(line) for line in stream]
        release, = (e for e in events if e.get("event") == "turn_release")
        zeros = [e for e in events if e.get("event") == "sent" and e.get("phase") == "post"]
        first = zeros[0]
        attempt, = (e for e in events if e.get("event") == "send_attempt" and e.get("seq") == first["seq"])
        stamp = result.get("first_post_zero_send_ns")
        if right_v2:
            axes = ("x", "y", "yaw")
            sends = [e for e in events if e.get("event") in ("send_attempt", "sent")]
            moves = [e for e in sends if e.get("event") == "sent" and e.get("phase") == "move"]
            sample, = (e for e in events if e.get("event") == "turn_imu" and e.get("stage") == "slow"
                       and e.get("board_ns") == release["board_ns"])
            received = release.get("receive_mono_ns")
            age = release.get("release_sample_age_ms")
            if (type(received) is not int or type(stamp) is not int or not _number(age)
                    or not 0 <= age <= FINE_IMU_MAX_AGE_NS / 1e6):
                return None
            decision = received + round(age * 1e6)
            if (received != sample.get("receive_mono_ns")
                    or not decision <= sample["host_mono_ns"] <= release["host_mono_ns"] <= stamp
                    or stamp - decision > SCHEDULER_LIMIT_NS):
                return None
            if (not moves or any(tuple(m[k] for k in axes) != (0, 0, -0.18)
                                 or m["host_mono_ns"] > release["host_mono_ns"] for m in moves)
                    or any(tuple(e[k] for k in axes) != (0, 0, 0) for e in sends
                           if e["seq"] >= first["seq"] or e["host_mono_ns"] >= attempt["host_mono_ns"])):
                return None
        if (release["control_profile"] == result.get("control_profile") and release["control_profile"] in SETTLED_ANGLE_PROFILES
                and type(stamp) is int and release["host_mono_ns"] <= attempt["host_mono_ns"] <= stamp <= first["host_mono_ns"]
                and attempt.get("phase") == "post" and all(first[k] == 0 for k in ("x", "y", "yaw"))
                and type(release["board_ns"]) is int and release["board_ns"] == result.get("release_board_ns")):
            return release
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError):
        pass
    return None


def _right_release_matches(release, result, raw_degrees):
    """Rebuild the signed release decision from the archived quaternion and fixed calibration."""
    low, high = v2_release_window(-60)
    center = (low + high) / 2
    progress = -raw_degrees
    if progress < center - 1e-4:
        return False

    def close(value, expected):
        return _number(value) and abs(value - expected) <= 1e-4

    if not (close(release.get("measured_yaw_deg"), raw_degrees)
            and close(result.get("zero_request_yaw_deg"), raw_degrees)
            and close(release.get("release_threshold_deg"), -center)):
        return False
    # The controller decides with its unrounded double. Use that angle for classifying
    # an exact boundary after independently comparing it with the native quaternion.
    status = "in_window" if -release["measured_yaw_deg"] < high else "missed_above_window"
    magnitude, tolerance = 60, turn_profile(-60).tolerance_deg
    expected = dict(release_progress_deg=progress, release_window_low_deg=low,
                    release_window_high_deg=high, release_window_margin_deg=min(progress-low, high-progress),
                    release_loss_min_deg=high - (magnitude + tolerance),
                    release_loss_max_deg=low - (magnitude - tolerance),
                    release_poll_period_ms=FINE_RELEASE_POLL_NS / 1e6)
    age = release.get("release_sample_age_ms")
    tick = release.get("release_decision_tick")
    if (not _number(age) or not 0 <= age <= FINE_IMU_MAX_AGE_NS / 1e6
            or tick not in ("command_tick", "fine_poll")):
        return False
    return all(row.get("release_window_basis") == "directional_progress_deg"
               and row.get("release_window_status") == status and row.get("release_decision_tick") == tick
               and row.get("release_sample_age_ms") == age
               and all(close(row.get(key), value) for key, value in expected.items())
               for row in (release, result))


def verify_turn_angle(raw_path, result, *, expected_target_deg=TARGET_DEG, journal_path=None,
                      expected_control_profile=None, expected_schedule=None):
    """Inspect a sealed local trial. Missing, interrupted or corrupt evidence is reportable."""
    issues = []
    report = dict(
        status="incomplete",
        issues=issues,
        samples=0,
        target_yaw_deg=expected_target_deg,
        target_tolerance_deg=None,
        settling_window_yaw_span_deg=None,
        settling_peak_abs_gyro_rad_s=None,
        settling_sample_count=0,
        gyro_bias_rad_s=None,
        gyro_bias_source=None,
        reported_yaw_deg=None,
        measured_yaw_deg=None,
        target_error_deg=None,
        replay_difference_deg=None,
        gyro_integral_deg=None,
        max_board_gap_ms=None,
        max_host_gap_ms=None,
        endpoint_method="exact_board_timestamps",
    )
    if not _number(expected_target_deg):
        issues.append("invalid_expected_target")
        return report
    try:
        tolerance = turn_profile(expected_target_deg).tolerance_deg
    except ValueError:
        issues.append("invalid_expected_target")
        return report
    report["target_tolerance_deg"] = tolerance
    if not isinstance(result, dict):
        issues.append("missing_controller_result")
        return report
    profile = result.get("control_profile", "standard")
    if isinstance(expected_schedule, dict):
        expected_control_profile = expected_schedule.get("control_profile", "standard")
    if expected_control_profile is not None and profile != expected_control_profile:
        issues.append("control_profile_mismatch")
    right_v2 = expected_target_deg == -60 and SETTLED_ANGLE_V2 in (expected_control_profile, profile)
    if right_v2 or (expected_control_profile == SETTLED_ANGLE_V2 and expected_schedule is not None):
        try:
            schedule = expected_schedule or {}
            validate_settled_angle(expected_target_deg, schedule.get("requested_turn_rate_rad_s"), SETTLED_ANGLE_V2)
            recorded_turn_rates(expected_target_deg, schedule)
            if schedule.get("calibration_run_uuids") != list(settled_calibration_runs(expected_target_deg, SETTLED_ANGLE_V2)):
                raise ValueError("calibration trial mismatch")
        except (ValueError, AttributeError):
            issues.append("invalid_settled_angle_calibration")
    start, end = result.get("first_imu_board_ns"), result.get("last_imu_board_ns")
    if type(start) is not int or type(end) is not int or not 0 < start < end:
        issues.append("invalid_imu_endpoints")
        return report
    report.update(first_imu_board_ns=start, last_imu_board_ns=end)
    span_limit, gyro_limit = settling_limits(tolerance)
    report.update(settling_gyro_limit_rad_s=gyro_limit, settling_yaw_span_limit_deg=span_limit)
    bias, source = _baseline_bias(result, journal_path)
    if _number(bias) and abs(bias) <= STILL_RATE:
        report.update(gyro_bias_rad_s=bias, gyro_bias_source=source)
    else:
        issues.append("missing_or_invalid_gyro_bias")
        bias = None
    online = result.get("measured_yaw_deg")
    if not _number(online):
        issues.append("invalid_reported_yaw")
    else:
        report["reported_yaw_deg"] = online
    if (
        not _number(result.get("target_yaw_deg"))
        or result["target_yaw_deg"] != expected_target_deg
    ):
        issues.append("unexpected_target")
    if "target_tolerance_deg" in result and (
        not _number(result["target_tolerance_deg"])
        or result["target_tolerance_deg"] != tolerance
    ):
        issues.append("unexpected_tolerance")
    if (
        result.get("imu_settled") is not True
        or result.get("arbiter_zero_observed") is not True
    ):
        issues.append("controller_did_not_settle")

    # Exact endpoints avoid blending across a fault or silently shortening a maneuver.
    window = []
    previous_board = None
    try:
        load_vendor()  # Supplies the native codec path in a new offline export process; opens no transport.
        with gzip.open(raw_path, "rb") as source:
            for line in source:
                _, host, topic, wire = json.loads(line)
                if topic != "latentos/imu":
                    continue
                board, yaw, gyro = decode_imu_heading(bytes.fromhex(wire))
                if (
                    type(host) is not int
                    or previous_board is not None
                    and board <= previous_board
                ):
                    issues.append("invalid_imu_timestamp_order")
                    return report
                previous_board = board
                if start <= board <= end:
                    window.append((board, host, yaw, gyro))
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
        struct.error,
        zlib.error,
    ) as exc:
        issues.append("imu_raw_unreadable")
        report["detail"] = str(exc)
        return report
    report["samples"] = len(window)
    if not window or window[0][0] != start or window[-1][0] != end:
        issues.append("missing_exact_imu_endpoint")
        return report
    if profile in SETTLED_ANGLE_PROFILES or expected_control_profile in SETTLED_ANGLE_PROFILES:
        release = _release_event(journal_path, result, right_v2=right_v2)
        release_row = next((row for row in window if release and row[0] == release["board_ns"]), None)
        if release_row is None:
            issues.append("unverified_settled_angle_release")
        else:
            release_board = release_row[0]
            report["release_board_ns"] = release_board
            if right_v2:
                raw_degrees = math.degrees(math.remainder(release_row[2] - window[0][2], math.tau))
                report["raw_release_yaw_deg"] = raw_degrees
                if not _right_release_matches(release, result, raw_degrees):
                    issues.append("right_release_imu_mismatch")
            report["zero_dwell_s"] = (end - release_board) / 1e9
            ended = result.get("end_mono_ns")
            if (end - release_board < 1_000_000_000 or type(ended) is not int
                    or ended - result["first_post_zero_send_ns"] < 1_000_000_000):
                issues.append("settled_angle_zero_dwell_too_short")

    angle = gyro_angle = 0.0
    max_board_gap = max_host_gap = 0
    min_host_gap = None
    jump = False
    tail_start = end - 500_000_000
    tail_angles = []
    boundary_gyro = None
    for left, right in zip(window, window[1:]):
        db, dh = right[0] - left[0], right[1] - left[1]
        max_board_gap, max_host_gap = max(max_board_gap, db), max(max_host_gap, dh)
        min_host_gap = dh if min_host_gap is None else min(min_host_gap, dh)
        dt = db / 1e9
        step = math.remainder(right[2] - left[2], math.tau)
        if left[0] <= tail_start < right[0]:
            # Evaluate the exact 500 ms boundary even when it lies between IMU packets.
            fraction = (tail_start - left[0]) / db
            tail_angles.append(math.degrees(angle + step * fraction))
            boundary_gyro = left[3] + fraction * (right[3] - left[3])
        angle += step
        if right[0] > tail_start:
            tail_angles.append(math.degrees(angle))
        gyro_angle += (left[3] + right[3]) * 0.5 * dt
        jump |= (
            abs(step) > dt + 0.02
        )  # Same low-speed turn envelope as the live heading observer.
    degrees = math.degrees(angle)
    error = degrees - expected_target_deg
    report.update(
        measured_yaw_deg=degrees,
        target_error_deg=error,
        gyro_integral_deg=math.degrees(gyro_angle),
        max_board_gap_ms=max_board_gap / 1e6,
        max_host_gap_ms=max_host_gap / 1e6,
    )
    if max_board_gap > 10_000_000:
        issues.append("imu_board_gap_over_10ms")
    if min_host_gap < 0 or max_host_gap > 20_000_000:
        issues.append("imu_host_time_discontinuity")
    if jump:
        issues.append("imu_heading_jump")
    if start <= tail_start and tail_angles:
        span = max(tail_angles) - min(tail_angles)
        report["settling_window_yaw_span_deg"] = span
        rates = [gyro for board, _, _, gyro in window if board >= tail_start]
        report["settling_sample_count"] = len(rates)
        if bias is not None:
            peak = max(abs(gyro - bias) for gyro in rates)
            if boundary_gyro is not None:
                peak = max(peak, abs(boundary_gyro - bias))
            report["settling_peak_abs_gyro_rad_s"] = peak
            if peak > gyro_limit:
                issues.append("raw_gyro_did_not_settle")
        if span > span_limit + 1e-5 or any(
            abs(a - expected_target_deg) > tolerance + 1e-5 for a in tail_angles
        ):
            issues.append("raw_imu_did_not_settle")
    else:
        issues.append("insufficient_settling_window")
    if abs(error) > tolerance + 1e-5:
        issues.append("turn_outside_tolerance")
    if _number(online):
        report["replay_difference_deg"] = degrees - online
        # Both endpoints represent the same native quaternions. Allow floating-point roundoff.
        if abs(degrees - online) > 1e-4:
            issues.append("controller_disagrees_with_raw_imu")
    if "error_deg" in result and (
        not _number(result["error_deg"]) or abs(error - result["error_deg"]) > 1e-4
    ):
        issues.append("reported_error_disagrees_with_raw_imu")
    if not issues:
        report["status"] = "verified"
    return report


def recheck_sealed_turn(trial, metadata, sealed, degrees):
    """Regrade raw evidence when reading a sealed turn, keeping the archived bytes unchanged."""
    original = sealed.get("turn_angle") or {}
    angle = verify_turn_angle(trial / "data/raw.jsonl.gz", metadata.get("result"),
                              expected_target_deg=degrees, journal_path=trial / "commands.jsonl",
                              expected_schedule=metadata.get("schedule") or {})
    if not original or original.get("target_yaw_deg") != degrees:
        angle["issues"].append("sealed_turn_target_mismatch")
    if original.get("status") == "verified":
        previous = original.get("measured_yaw_deg")
        measured = angle["measured_yaw_deg"]
        if not _number(previous) or not _number(measured) or abs(previous - measured) > 1e-4:
            angle["issues"].append("sealed_imu_result_mismatch")
    else:
        angle["issues"] = list(dict.fromkeys([*original.get("issues", ()), *angle["issues"]]))
        if not angle["issues"]:
            angle["issues"].append("sealed_imu_replay_unverified")
    if angle["issues"]:
        angle["status"] = "incomplete"
    status = sealed["status"] if angle["status"] == "verified" else "incomplete"
    return dict(sealed, status=status, turn_angle=angle)
