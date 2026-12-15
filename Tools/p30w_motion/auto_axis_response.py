"""Offline P30W MIT markers and feedback. No transport or physical motion verdict."""

from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import struct
import zlib

from auto_action_drive import AXIS_ACTIONS, ZERO, same_velocity
from auto_axis_evidence import GAP_NS, _sample
from capture import REQUIRED

MS = 1_000_000
_, STATE, MIT = REQUIRED
LEGS = ("FL", "RL", "FR", "RR")
JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf", "foot"))
# LatentOS v1 codecs. Each P30W packet has a 26-byte envelope, 272 bytes
# of length-prefixed joint names, then column-major 16-axis fields.
SCHEMAS = {
    MIT: (0xAAD60186E8DFB393, struct.Struct("<96d16h")),
    STATE: (0x04CE1C56C31CAD3A, struct.Struct("<48d80h")),
}


class Invalid(ValueError):
    pass


def _require(ok, issue):
    if not ok:
        raise Invalid(issue)


@lru_cache(maxsize=16)
def _order(data):
    names = []
    offset = 0
    for _ in range(16):
        (size,) = struct.unpack_from("<I", data, offset)
        offset += 4
        names.append(data[offset : offset + size].decode())
        offset += size
    _require(offset == len(data) and set(names) == set(JOINTS), "invalid_joint_names")
    return tuple(names.index(name) for name in JOINTS)


def _decode(topic, wire):
    data = bytes.fromhex(wire)
    schema, body = SCHEMAS[topic]
    *header, board, count = struct.unpack_from("<4sBBHQbqb", data)
    _require(
        header == [b"LOCD", 1, 0, 0, schema, 1] and board > 0 and count == 16, "invalid_joint_packet"
    )
    order = _order(data[26:298])
    values = body.unpack(data[298:])
    _require(all(map(math.isfinite, values)), "nonfinite_joint_data")
    if topic == STATE:
        _require(all(state == 4096 for state in values[80:96]), "joint_feedback_state")
        _require(not any(values[96:112]), "joint_feedback_error")
        return board, None, tuple(abs(values[16 + i]) for i in order[3::4])
    beat = values[96]
    _require(0 <= beat < 200 and all(b == beat for b in values[96:]), "invalid_mit_heartbeat")
    # Preserve the old C audit's exact signature, including free stand wheel effort
    # and free walk wheel velocity. Neither establishes physical movement.
    walk = values[80 + order[0]] == 110
    for axis, i in enumerate(order):
        q, v, effort, kp, kd, cap = values[i:96:16]
        if axis % 4 == 3:
            valid = (q, kp, kd, cap) == (0, 0, 3 if walk else 5, 60) and (effort if walk else v) == 0
        else:
            valid = (v, effort, kp, kd, cap) == (0, 0, 80, 9, 110 if walk else 150)
        _require(valid, "unknown_mit_mode")
    return board, beat, "walk" if walk else "stand"


def _window(readback, info, lo, hi):
    target = AXIS_ACTIONS[info["action"]]
    _require(
        info["execution_status"] == "finished"
        and info["target"] == dict(zip(("x", "y", "yaw"), target)),
        "invalid_axis_metadata",
    )
    prev_host, prev_board = lo, None
    start = end = None
    with gzip.open(readback, "rb") as stream:
        for line in stream:
            host, board, velocity = _sample(json.loads(line))
            _require(
                line.endswith(b"\n")
                and 0 <= host - prev_host <= GAP_NS
                and host < hi
                and (prev_board is None or 0 < board - prev_board <= GAP_NS),
                "se2_gap",
            )
            if same_velocity(velocity, target):
                _require(prev_board is not None and end is None, "unbracketed_axis_target")
                if start is None:
                    start = board
            else:
                _require(same_velocity(velocity, ZERO), "conflicting_axis_target")
                if start is not None and end is None:
                    end = board
            prev_host, prev_board = host, board
    _require(
        hi - prev_host <= GAP_NS and end is not None and end - start >= 450 * MS, "missing_axis_window"
    )
    return start, end


def _observe(raw, lo, hi, start, end):
    previous, first = {}, {}
    beat = first_walk = None
    tail = set()
    peaks = dict.fromkeys(LEGS, 0.0)
    with gzip.open(raw, "rb") as stream:
        for line in stream:
            wall, host, topic, wire = json.loads(line)
            _require(
                line.endswith(b"\n")
                and type(wall) is int
                and wall > 0
                and type(host) is int
                and lo <= host < hi,
                "invalid_raw_record",
            )
            if topic == REQUIRED[0]:
                continue  # IMU validity belongs to the telemetry gate.
            board, tick, value = _decode(topic, wire)
            h, b = previous.get(topic, (lo, board - 1))
            _require(0 <= host - h <= 20 * MS and 0 < board - b <= 4 * MS, "joint_stream_gap")
            previous[topic] = host, board
            first.setdefault(topic, board)
            if topic == MIT:
                _require(beat is None or tick == (beat + 1) % 200, "mit_heartbeat_gap")
                beat = tick
                if start - 100 * MS <= board < start:
                    _require(value == "stand", "initial_stand_unverified")
                if start <= board < end and value == "walk" and first_walk is None:
                    first_walk = board
                if end - 100 * MS <= board < end:
                    tail.add(value)
            elif start <= board < end:
                for leg, speed in zip(LEGS, value):
                    peaks[leg] = max(peaks[leg], speed)
    for topic in SCHEMAS:
        _require(
            topic in first
            and first[topic] <= start - 100 * MS
            and previous[topic][1] >= end
            and hi - previous[topic][0] <= 20 * MS,
            "missing_joint_coverage",
        )
    _require(bool(tail), "missing_tail")
    return first_walk, tail.pop() if len(tail) == 1 else "mixed", peaks


def axis_response(raw: Path, readback: Path, info: dict) -> dict:
    """Compare board timestamps in [first selected target, first subsequent zero)."""
    result = dict(
        status="unavailable",
        issues=[],
        physical_motion_verified=False,
        first_walk_board_ns=None,
        walk_delay_ms=None,
        tail_100ms="unknown",
        target_start_board_ns=None,
        target_end_board_ns=None,
        wheel_peak_abs_rad_s=None,
    )
    try:
        lo, hi = info["start_ns"], info["end_ns"]
        _require(type(lo) is int and type(hi) is int and 0 <= lo < hi, "invalid_trial_window")
        start, end = _window(readback, info, lo, hi)
        walk, tail, peaks = _observe(raw, lo, hi, start, end)
        result.update(
            status="available",
            target_start_board_ns=start,
            target_end_board_ns=end,
            first_walk_board_ns=walk,
            tail_100ms=tail,
            wheel_peak_abs_rad_s=peaks,
            walk_delay_ms=None if walk is None else (walk - start) / MS,
        )
    except Invalid as exc:
        result["issues"].append(str(exc))
    except (
        OSError,
        EOFError,
        zlib.error,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        struct.error,
        OverflowError,
        RecursionError,
    ):
        result["issues"].append("invalid_axis_response_input")
    return result
