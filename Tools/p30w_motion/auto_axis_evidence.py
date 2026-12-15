"""Offline evidence for a single-axis SE2 request. No device or SDK imports."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

from auto_action_drive import (
    AXIS_ACTIONS,
    ECHO_GRACE_NS,
    PERIOD_NS,
    RATE_HZ,
    SCHEDULER_LIMIT_NS,
    LEFT_CHECK_TICKS,
    TOLERANCE,
    ZERO,
    fixed_schedule,
    same_velocity,
)
from capture import SE2

# Equivalent to the local LatentOS Se2VelocityCommandData v1 on-wire schema.
WIRE = struct.Struct("<4sBBHQbqddd")
HEADER = (b"LOCD", 1, 0, 0, 0xA5A0714C5AD2F368, 1)
GAP_NS = 100_000_000  # Same raw SE2 limit as auto_action_data._arbitration.
FIELDS = ("x", "y", "yaw")


def _number(value):
    return type(value) in (int, float) and -math.inf < value < math.inf


def _velocity(row):
    values = tuple(row.get(k) for k in FIELDS)
    if not all(map(_number, values)):
        raise ValueError("invalid component")
    return values


def _records(path, source, problems, digest=None):
    reader = gzip.open if source == "se2" else open
    try:
        with reader(path, "rb") as rows:
            for line in rows:
                if digest is not None:
                    digest.update(line)
                try:
                    row = json.loads(line)
                    if not line.endswith(b"\n") or not isinstance(row, dict):
                        raise ValueError("invalid record")
                except (ValueError, RecursionError):
                    problems.add("invalid_" + source + "_record")
                    continue
                yield row
    except (OSError, EOFError, zlib.error, TypeError, ValueError):
        problems.add("unreadable_" + source)


def _metadata(info, action, phases, issues):
    start, end = info.get("start_ns"), info.get("end_ns")
    if info.get("execution_status") != "finished":
        issues.add("axis_trial_not_finished")
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        issues.add("invalid_axis_window")
        return None
    target = info.get("target")
    if (
        not isinstance(target, dict)
        or set(target) != set(FIELDS)
        or not all(map(_number, target.values()))
        or _velocity(target) != AXIS_ACTIONS[action]
    ):
        issues.add("invalid_axis_target")
    expected = {phase + "_s": count / RATE_HZ for phase, _, count in phases}
    expected["rate_hz"] = RATE_HZ
    schedule = info.get("schedule")
    if schedule != expected or not all(map(_number, schedule.values())):
        issues.add("invalid_axis_schedule")

    result = info.get("result")
    if not isinstance(result, dict):
        issues.add("missing_axis_result")
        return None
    count = sum(n for _, _, n in phases)
    lo, hi = result.get("start_mono_ns"), result.get("end_mono_ns")
    if (
        result.get("action") != action
        or type(result.get("send_count")) is not int
        or result["send_count"] != count
        or result.get("arbiter_zero_observed") is not True
        or result.get("physical_stop_verified") is not False
    ):
        issues.add("invalid_axis_result")
    if (
        type(lo) is not int
        or type(hi) is not int
        or not start <= lo < hi <= end
        or not 0 <= hi - lo - count * PERIOD_NS <= SCHEDULER_LIMIT_NS
    ):
        issues.add("invalid_axis_duration")
        return None
    return lo, hi


def _cross(values, target):
    return any(abs(v) > TOLERANCE for v, want in zip(values, target) if want == 0.0)


def _count_x(report, stream, x):
    # Keep even tiny nonzero components visible independently of the interlock tolerance.
    counts = report["longitudinal_x"][stream]
    counts["samples"] += 1
    if x != 0:
        counts["forward" if x > 0 else "reverse"] += 1


def _journal(path, phases, window, report, issues):
    expected = [(phase, target) for phase, target, n in phases for _ in range(n)]
    entries, previous, pending, edges = 0, None, None, {}
    for row in _records(path, "journal", issues):
        event = row.get("event")
        if ("longitudinal_x" in report and event in ("sent", "arbiter_sample", "axis_conflict")
                and _number(row.get("x"))):
            _count_x(report, "sent" if event == "sent" else "observer", row["x"])
        if event == "arbiter_sample":
            # The local observer may see an extra frame relative to the parent recorder.
            try:
                local = _velocity(row)
                if not same_velocity(local, ZERO) and not same_velocity(local, phases[1][1]):
                    issues.add("axis_arbiter_conflict")
            except ValueError:
                issues.add("invalid_axis_observer")
            continue
        if event not in ("send_attempt", "sent"):
            issues.add(
                "axis_arbiter_conflict" if event == "axis_conflict" else "invalid_axis_send_event"
            )
            continue
        index, outcome = divmod(entries, 2)
        entries += 1
        if (
            index >= len(expected)
            or type(row.get("seq")) is not int
            or row["seq"] != index + 1
            or event != ("send_attempt", "sent")[outcome]
        ):
            issues.add("invalid_axis_send_sequence")
            continue
        phase, target = expected[index]
        stamp = row.get("host_mono_ns")
        if type(stamp) is not int:
            issues.add("invalid_axis_send_time")
            continue
        try:
            values = _velocity(row)
        except ValueError:
            issues.add("invalid_axis_command")
            continue
        if event == "sent" and _cross(values, phases[1][1]):
            report["sent_cross_axis_count"] += 1
        if row.get("phase") != phase or not same_velocity(values, target):
            issues.add("axis_send_target_or_phase")
        if window is not None:
            due = window[0] + index * PERIOD_NS
            if not due <= stamp < window[1] or (not outcome and stamp - due > SCHEDULER_LIMIT_NS):
                issues.add("axis_send_outside_schedule")
        if previous is not None and stamp < previous:
            issues.add("invalid_axis_send_time")
        previous = stamp
        if not outcome:
            # The actual SDK call is bracketed by send_attempt and sent.
            if pending is not None and stamp - pending[0] < 3 * PERIOD_NS // 4:
                issues.add("axis_send_burst")
            pending = (stamp, values)
        elif pending is None or pending[1] != values:
            issues.add("unpaired_axis_send")
        else:
            edges.setdefault(phase, (pending[0], stamp))
    if entries != 2 * len(expected) or len(edges) != len(phases):
        issues.add("incomplete_axis_journal")
    return edges


def _sample(row):
    host, board = row.get("host_mono_ns"), row.get("send_time_ns")
    if (
        "decode_error" in row
        or row.get("topic") != SE2
        or type(host) is not int
        or host < 0
        or type(board) is not int
        or board <= 0
    ):
        raise ValueError("invalid SE2 record")
    values = _velocity(row)
    raw = WIRE.unpack(bytes.fromhex(row["wire_hex"]))
    if raw != (*HEADER, board, *values):
        raise ValueError("decoded values disagree with native packet")
    return host, board, values


def _readback(path, target, edges, report, issues, info):
    # The wire clock is for continuity. Command transitions and receipts use host time.
    start, end = info.get("start_ns"), info.get("end_ns")
    first = previous = None
    move, post = edges.get("move"), edges.get("post")
    onset = stop = None
    last_is_zero = False
    digest = hashlib.sha256()
    for row in _records(path, "se2", issues, digest):
        report["samples"] += 1
        try:
            host, board, values = _sample(row)
        except (KeyError, TypeError, ValueError, struct.error):
            issues.add("invalid_axis_se2")
            last_is_zero = False
            continue
        if type(start) is int and type(end) is int and not start <= host < end:
            issues.add("axis_receipt_outside_window")
        if previous and not (
            0 <= host - previous[0] <= GAP_NS and 0 < board - previous[1] <= GAP_NS
        ):
            issues.add("axis_receipt_interval")
        previous = host, board
        if "longitudinal_x" in report:
            _count_x(report, "readback", values[0])
        for k, value in zip(FIELDS, values):
            report["max_abs"][k] = max(report["max_abs"][k], abs(value))
        if _cross(values, target):
            issues.add("axis_cross_on_readback")
            report["cross_axis_count"] += 1
            if report["first_cross_axis_board_ns"] is None:
                report["first_cross_axis_board_ns"] = board
        last_is_zero = same_velocity(values, ZERO)
        if first is None:
            first = host
            if not last_is_zero:
                issues.add("missing_axis_initial_zero")
        if same_velocity(values, target):
            report["matched"] += 1
            if onset is None:
                onset = host
                if not move or host < move[0] or (post and host >= post[0]):
                    issues.add("axis_target_outside_move")
                elif host - move[1] >= ECHO_GRACE_NS:
                    issues.add("axis_target_echo_late")
            if stop is not None:
                issues.add("axis_target_restarted")
        elif last_is_zero:
            if onset is not None and stop is None:
                stop = host
                if not post or host < post[0]:
                    issues.add("axis_zero_before_stop")
                elif host - post[1] >= ECHO_GRACE_NS:
                    issues.add("axis_stop_echo_late")
        else:
            issues.add("axis_unexpected_velocity")
    report["readback_jsonl_sha256"] = digest.hexdigest()
    if first is None:
        issues.add("missing_axis_se2")
    elif type(start) is int and type(end) is int:
        if first - start > GAP_NS or end - previous[0] > GAP_NS:
            issues.add("axis_receipt_boundary")
    if onset is None:
        issues.add("missing_axis_target")
    report["final_zero_observed"] = bool(
        post and stop is not None and stop >= post[0] and last_is_zero
    )
    if not report["final_zero_observed"]:
        issues.add("missing_axis_final_zero")


def axis_evidence(readback: Path, journal: Path, info: dict) -> dict:
    """Audit the entire trial. A zero setpoint never verifies a physical stop."""
    issues = set()
    report = dict(
        issues=[],
        samples=0,
        matched=0,
        cross_axis_count=0,
        first_cross_axis_board_ns=None,
        max_abs=dict.fromkeys(FIELDS, 0.0),
        sent_cross_axis_count=0,
        final_zero_observed=False,
        physical_stop_verified=False,
    )
    action = info.get("action") if isinstance(info, dict) else None
    if not isinstance(action, str) or action not in AXIS_ACTIONS:
        report["issues"] = ["unknown_axis_action"]
        return report
    if action in LEFT_CHECK_TICKS:
        report["longitudinal_x"] = {
            source: dict(samples=0, forward=0, reverse=0)
            for source in ("sent", "observer", "readback")
        }
    phases = fixed_schedule(action)
    window = _metadata(info, action, phases, issues)
    edges = _journal(journal, phases, window, report, issues)
    _readback(readback, AXIS_ACTIONS[action], edges, report, issues, info)
    report["issues"] = sorted(issues)
    return report
