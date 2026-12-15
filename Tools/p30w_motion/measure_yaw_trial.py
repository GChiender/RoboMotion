"""Relative IMU yaw from a caller-selected, closed P30W raw motion window.

The target labels the trial and selects the sign of the reported thresholds.
It never selects endpoints or supplies the sign or revolutions of the estimate. A successful measurement is not an assessment of translation.
"""

from bisect import bisect_left, bisect_right
import gzip
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
import struct
import sys
import zlib

from auto_action_sdk import CODEC, IMU, TURN_IMU_WINDOW_NS, decode_imu_heading
from auto_action_turn import STILL_RATE

NS = 1_000_000_000
WINDOW = TURN_IMU_WINDOW_NS
ANGLES = (10, 15, 30, 60, 90, 180, 360, 1080)
THRESHOLDS = (10, 15, 30, 60, 90, 180, 360, 720, 1080)
SPAN_DEG = 0.5
CROSS_CHECK_DEG = 3.5


class _Invalid(ValueError):
    pass


def _rows(path):
    # Import just the data codec. No SDK client, transport or active session.
    sys.path.insert(0, str(os.environ.get("P30_SDK", CODEC)))
    try:
        from latentos.codec import ImuData  # noqa: F401
    finally:
        sys.path.pop(0)
    with gzip.open(path, "rb") as stream:
        for line in stream:
            wall, host, topic, payload = json.loads(line)
            if (
                not line.endswith(b"\n")
                or type(wall) is not int
                or wall <= 0
                or type(host) is not int
                or host <= 0
            ):
                raise _Invalid("invalid_raw_record")
            if topic != IMU:
                continue
            wire = bytes.fromhex(payload)
            board, yaw, gyro = decode_imu_heading(wire)
            # LatentOS v1: strip the nested schema and clock fields. A changing
            # envelope alone does not show fresh physical measurements.
            signal = wire[34:58] + wire[67:91] + wire[100:132]
            yield board, host, yaw, gyro, signal


def _crossings(times, angles, baseline, sign):
    """First directed crossing of each threshold, on the original board clock.

    Linear interpolation is restricted to a single validated IMU interval.
    Compare to the initial quiet heading, but count elapsed time from frame zero.
    """
    rows = []
    before = sign * (angles[0] - baseline)
    for i in range(1, len(times)):
        angle = THRESHOLDS[len(rows)]
        after = sign * (angles[i] - baseline)
        # Allow only roundoff of the cumulative floating-point sum.
        if before < angle and after > before and after >= angle - 1e-9:
            fraction = min(1.0, (angle - before) / (after - before))
            stamp = times[i - 1] + round((times[i] - times[i - 1]) * fraction)
            rows.append(dict(angle_deg=sign * angle, elapsed_s=(stamp - times[0]) / NS, board_ns=stamp))
            if len(rows) == len(THRESHOLDS):
                break
        before = after
    return rows


def _review(path, report):
    times, angles, rates = [], [], []
    signal = None
    previous_host = previous_yaw = None
    max_board = max_host = 0
    yaw_deg = 0.0
    for board, host, yaw, gyro, values in _rows(path):
        report["samples"] += 1
        if times:
            db, dh = board - times[-1], host - previous_host
            max_board, max_host = max(max_board, db), max(max_host, dh)
            report.update(max_board_gap_ms=max_board / 1e6, max_host_gap_ms=max_host / 1e6)
            if not 0 < db <= 10_000_000:
                raise _Invalid("imu_board_gap_or_order")
            if not 0 <= dh <= 20_000_000:
                raise _Invalid("imu_host_gap_or_order")
            step = math.remainder(yaw - previous_yaw, math.tau)
            bound = max(1.0, abs(gyro), abs(rates[-1])) * db / NS + 0.02
            if abs(step) > min(math.pi / 2, bound):
                raise _Invalid("imu_heading_jump")
            yaw_deg += math.degrees(step)
        if values != signal:
            last_change, signal = board, values
        elif board - last_change >= 100_000_000:
            raise _Invalid("imu_frozen_payload")
        if yaw != previous_yaw or abs(gyro) <= STILL_RATE:
            last_heading = board
        elif board - last_heading >= 100_000_000:
            raise _Invalid("imu_heading_frozen")
        times.append(board)
        angles.append(yaw_deg)
        rates.append(gyro)
        previous_host, previous_yaw = host, yaw
    if not times:
        raise _Invalid("missing_imu")
    duration = times[-1] - times[0]
    report.update(start_board_ns=times[0], end_board_ns=times[-1], duration_s=duration / NS)
    if duration < 2 * WINDOW + 200_000_000:
        raise _Invalid("insufficient_imu_window")
    # Include the immediately bracketing samples so neither quiet window is
    # silently shortened by timestamp jitter.
    a = bisect_left(times, times[0] + WINDOW) + 1
    b = bisect_right(times, times[-1] - WINDOW) - 1
    bias = fmean(rates[:a])
    report["gyro_bias_rad_s"] = bias
    if abs(bias) > STILL_RATE:
        raise _Invalid("initial_bias_too_large")
    for name, section in (("initial", slice(None, a)), ("final", slice(b, None))):
        span = max(angles[section]) - min(angles[section])
        peak = max(abs(g - bias) for g in rates[section])
        report[name + "_span_deg"] = span
        report[name + "_peak_gyro_rad_s"] = peak
        if span > SPAN_DEG or peak > STILL_RATE:
            raise _Invalid(name + "_yaw_not_settled")
    if max(angles) - min(angles) <= SPAN_DEG:
        raise _Invalid("no_resolvable_yaw_change")

    # Body gyro Z is a separate low-tilt consistency check, not an external
    # heading reference. Compare both net angle and rolling 800 ms differences.
    integrated = [0.0]
    left = 0
    worst = 0.0
    for i in range(1, len(times)):
        dt = (times[i] - times[i - 1]) / NS
        integrated.append(integrated[-1] + math.degrees(((rates[i] + rates[i - 1]) * 0.5 - bias) * dt))
        while times[left + 1] <= times[i] - 800_000_000:
            left += 1
        worst = max(worst, abs((integrated[i] - integrated[left]) - (angles[i] - angles[left])))
    baseline = median(angles[:a])
    measured = median(angles[b:]) - baseline
    check = median(integrated[b:]) - median(integrated[:a])
    if not all(map(math.isfinite, (check, worst))):
        raise _Invalid("nonfinite_gyro_integral")
    report.update(gyro_deg=check, gyro_difference_deg=check - measured, max_local_difference_deg=worst)
    if max(abs(check - measured), worst) > CROSS_CHECK_DEG:
        raise _Invalid("gyro_heading_disagreement")
    report["crossings"] = _crossings(times, angles, baseline, 1 if report["target_deg"] > 0 else -1)
    report.update(status="available", measured_deg=measured, error_deg=measured - report["target_deg"])


def measure_yaw_trial(raw_path: Path, target_deg: float) -> dict:
    """Signed degrees, left positive. Error is measured minus requested, unwrapped."""
    report = dict(
        status="unavailable",
        issues=[],
        crossings=[],
        target_deg=None,
        measured_deg=None,
        error_deg=None,
        gyro_deg=None,
        gyro_difference_deg=None,
        samples=0,
        duration_s=None,
        start_board_ns=None,
        end_board_ns=None,
        in_place_verified=False,
        max_board_gap_ms=None,
        max_host_gap_ms=None,
        gyro_bias_rad_s=None,
        max_local_difference_deg=None,
        initial_span_deg=None,
        final_span_deg=None,
        initial_peak_gyro_rad_s=None,
        final_peak_gyro_rad_s=None,
    )
    try:
        if type(target_deg) not in (int, float) or abs(target_deg) not in ANGLES:
            raise _Invalid("unsupported_target")
        report["target_deg"] = float(target_deg)
        _review(raw_path, report)
    except _Invalid as exc:
        report["issues"].append(str(exc))
    except ImportError:
        report["issues"].append("missing_imu_codec")
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
        struct.error,
        zlib.error,
    ):
        report["issues"].append("invalid_imu_recording")
    return report
