"""Observe the fixed five-second post-action IMU endpoint from sealed local shards."""

import bisect
import gzip
import json
import math
from pathlib import Path
import statistics
import struct
import zlib

from auto_action_data import GAP_NS, _first_host, _motion_codec
from auto_action_drive import ECHO_GRACE_NS, SCHEDULER_LIMIT_NS, ZERO, same_velocity
from auto_action_sdk import decode_imu_heading, load_vendor
from auto_action_turn import STILL_RATE, settling_limits, turn_degrees, turn_profile
from capture import SE2

NS = 1_000_000_000
MS = 1_000_000
WINDOW_NS = NS // 2


class _Unavailable(Exception):
    pass


def _require(ok, reason):
    if not ok:
        raise _Unavailable(reason)


def _jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _context(trial, meta, target):
    session = trial.parent.parent
    rel = Path(meta["source"])
    source = (session / rel).resolve()
    parent = json.loads((session / "session.json").read_text())
    _require(not rel.is_absolute() and source.is_relative_to(session), "capture_identity_mismatch")
    local = parent if source == session else json.loads((source / "session.json").read_text())
    _require(trial.parent.name == "自动补录" and trial.name == meta["name"]
             and turn_degrees(meta["action"]) == target == meta["target"]["relative_yaw_deg"]
             and meta["run_uuid"] and meta["device"] and meta["boot_id"] and meta["capture_id"]
             and meta["source_capture_id"] == local["capture_id"]
             and meta["capture_id"] == parent["capture_id"]
             and (source == session or local["parent_capture_id"] == meta["capture_id"])
             and all(m["boot_id"] == meta["boot_id"] and m["device"] == meta["device"]
                     and m["source_kind"] == "real" for m in (parent, local)), "capture_identity_mismatch")
    start, end = meta["start_ns"], meta["end_ns"]
    _require(0 < start < end and meta["execution_status"] in ("finished", "aborted", "interrupted"),
             "missing_trial_end")
    markers = _jsonl(session / "markers.jsonl")
    own = [r for r in markers if r.get("run_uuid") == meta["run_uuid"] and r.get("name") == trial.name]
    _require([(r["event"], r["host_mono_ns"]) for r in own] == [("start", start), ("end", end)],
             "trial_marker_mismatch")
    until = end + 5 * NS
    _require(not any(r.get("event") in ("start", "end") and start <= r["host_mono_ns"] <= until
                     and r not in own for r in markers), "overlapping_action_marker")
    return session, source, until


def _check_capture_events(base, topics, lo, hi):
    """A declared transport or stream gap is evidence even if timestamps look regular."""
    events = _jsonl(base / "events.jsonl")
    tunnel = base / "tunnel.jsonl"
    if tunnel.exists():
        events.extend(_jsonl(tunnel))
    open_intervals = {}
    pairs = {"topic_silent": "topic_resumed", "transport_down": "transport_up",
             "ssh_down": "ssh_up"}
    for event in sorted(events, key=lambda r: r["host_mono_ns"]):
        kind, host, topic = event["event"], event["host_mono_ns"], event.get("topic")
        if topic is not None and topic not in topics:
            continue
        start = event.get("gap_start_mono_ns", event.get("first_mono_ns", host))
        end = event.get("gap_end_mono_ns", event.get("last_mono_ns", host))
        if kind in pairs:
            open_intervals.setdefault((pairs[kind], topic), start)
        elif kind in pairs.values():
            if (kind, topic) not in open_intervals and "gap_start_mono_ns" not in event:
                continue
            start = open_intervals.pop((kind, topic), start)
        elif kind not in {"queue_loss", "udp_sequence_discontinuity", "sequence_gap", "frame_flagged",
                          "stream_end", "capture_stop", "capture_start"}:
            continue
        _require(end < lo or start > hi, "capture_discontinuity")
    _require(all(start > hi for start in open_intervals.values()), "capture_discontinuity")


def _command_edges(trial, meta, target):
    journal = _jsonl(trial / "commands.jsonl")
    refs = [r for r in journal if r.get("event") == "turn_reference"]
    _require(len(refs) == 1, "missing_turn_reference")
    ref = refs[0]
    result = meta.get("result") or {}
    _require(ref["board_ns"] == result.get("first_imu_board_ns") and math.isfinite(ref["yaw_rad"])
             and abs(ref["gyro_bias_rad_s"]) <= STILL_RATE
             and ref["gyro_bias_rad_s"] == result.get("gyro_bias_rad_s", ref["gyro_bias_rad_s"]),
             "turn_reference_mismatch")
    sent = [r for r in journal if r.get("event") == "sent"]
    moves = [r for r in sent if r.get("phase") == "move"]
    _require(moves and all(r["x"] == r["y"] == 0 and target * r["yaw"] > 0 for r in moves),
             "missing_signed_turn_request")
    stops = [r for r in sent if r.get("phase") in ("post", "abort") and r["seq"] > moves[0]["seq"]]
    _require(stops and moves[-1]["seq"] < stops[0]["seq"], "missing_sdk_zero")
    zero = stops[0]
    _require(all(same_velocity((r["x"], r["y"], r["yaw"]), ZERO) for r in sent if r["seq"] >= zero["seq"]),
             "subsequent_nonzero_request")
    attempts = [r for r in journal if r.get("event") == "send_attempt" and r.get("seq") == zero["seq"]]
    _require(len(attempts) == 1 and attempts[0]["phase"] == zero["phase"]
             and same_velocity(tuple(attempts[0][k] for k in ("x","y","yaw")), ZERO)
             and meta["start_ns"] <= ref["host_mono_ns"] <= moves[0]["host_mono_ns"]
             <= moves[-1]["host_mono_ns"] <= attempts[0]["host_mono_ns"]
             <= zero["host_mono_ns"] <= meta["end_ns"], "invalid_zero_sequence")
    before = [r for r in journal if r.get("event") == "turn_imu" and r["host_mono_ns"] <= attempts[0]["host_mono_ns"]]
    newest = before[-1] if before else ref
    decision = newest if (newest.get("stage") in ("fast", "slow") and
                          attempts[0]["host_mono_ns"] - newest["host_mono_ns"] <= SCHEDULER_LIMIT_NS) else None
    return ref, moves[-1], zero, attempts[0]["host_mono_ns"], newest, decision


def _shard_rows(base, topic, lo, hi, paths):
    files = sorted((base / "raw").glob("*.jsonl.gz"))
    left = max(0, bisect.bisect_right(files, lo, key=_first_host) - 1)
    right = bisect.bisect_right(files, hi, key=_first_host)
    for path in files[left:right]:
        paths.append(path)
        with gzip.open(path, "rb") as rows:
            for line in rows:
                _, host, t, wire = json.loads(line)
                if t == topic and lo <= host <= hi:
                    yield host, bytes.fromhex(wire)


def _continuous(rows, board_gap, host_gap, reason):
    for a, b in zip(rows, rows[1:]):
        db, dh = b[1] - a[1], b[0] - a[0]
        if not (0 < db <= board_gap and 0 <= dh <= host_gap):
            raise _Unavailable(reason, dict(previous_board_ns=a[1], board_ns=b[1],
                                            board_gap_ms=db/MS, host_gap_ms=dh/MS))


def _hold_after_endpoint(result, board, angles, zero_ns, target, tolerance, median):
    """Compare the exact last controller sample to all subsequently recorded IMU samples."""
    stamp = result.get("last_imu_board_ns")
    reported = result.get("measured_yaw_deg")
    if (type(stamp) is not int or not zero_ns <= stamp <= board[-1] - WINDOW_NS
            or type(reported) not in (int, float) or not math.isfinite(reported)):
        return None
    start = bisect.bisect_left(board, stamp)
    endpoint = angles[start]
    if board[start] != stamp or abs(endpoint - reported) > 1e-4:
        return None
    first_outside = next((board[j] for j in range(start, len(board))
                          if abs(angles[j] - target) > tolerance + 1e-5), None)
    values = angles[start:]
    return dict(start_board_ns=stamp, end_board_ns=board[-1], samples=len(values),
                within_tolerance=first_outside is None, first_outside_board_ns=first_outside,
                max_abs_error_deg=max(abs(a-target) for a in values),
                max_abs_drift_deg=max(abs(a-endpoint) for a in values),
                tail_minus_endpoint_deg=median-endpoint)


def _checkpoints(board, angles, decision_ns, median):
    """Compare two fixed delays on the board clock to the independently observed late median."""
    rows = []
    for seconds in (1, 3):
        stamp = decision_ns + seconds * NS
        j = bisect.bisect_left(board, stamp)
        if j >= len(board):
            break
        fraction = (stamp - board[j-1]) / (board[j] - board[j-1])
        yaw = angles[j-1] + fraction * (angles[j] - angles[j-1])
        later_peak = max(abs(y - median) for y in angles[j:])
        rows.append(dict(seconds=seconds, board_ns=stamp, yaw_deg=yaw, delta_to_tail_deg=yaw-median,
                         max_abs_delta_to_tail_from_here_deg=max(abs(yaw-median), later_peak)))
    return rows


def _measure(trial, meta, target):
    session, source, until = _context(trial, meta, target)
    ref, move, zero, attempt, newest, decision = _command_edges(trial, meta, target)
    if source == session:
        _check_capture_events(source, {"latentos/imu", SE2}, ref["host_mono_ns"], until)
    else:
        _check_capture_events(source, {"latentos/imu"}, ref["host_mono_ns"], until)
        _check_capture_events(session, {SE2}, attempt - GAP_NS, until)
    load_vendor()  # Load local binary codecs only.
    paths = []
    lo = ref["host_mono_ns"] - GAP_NS
    imu = [(h, *decode_imu_heading(w)) for h,w in _shard_rows(source, "latentos/imu", lo, until + GAP_NS, paths)]
    anchor = [i for i,r in enumerate(imu) if r[1] == ref["board_ns"]]
    _require(len(anchor) == 1 and abs(math.remainder(imu[anchor[0]][2] - ref["yaw_rad"], math.tau)) < 1e-6,
             "missing_exact_imu_reference")
    imu = imu[anchor[0]:]
    # Keep the last native sample at/before the fixed host deadline. Require a
    # bracketing sample so a truncated log cannot silently shorten the horizon.
    later = next((i for i,r in enumerate(imu) if r[0] > until), None)
    _require(later is not None and later > 1 and 0 <= until - imu[later-1][0] <= 20*MS, "missing_imu_window")
    _continuous(imu[:later+1], 10*MS, 20*MS, "imu_clock_discontinuity")
    imu = imu[:later]
    board = [r[1] for r in imu]
    angles = [0.]
    for a,b in zip(imu,imu[1:]):
        step = math.remainder(b[2] - a[2], math.tau)
        _require(abs(step) <= (b[1]-a[1])/NS + .02, "imu_heading_jump")
        angles.append(angles[-1] + math.degrees(step))

    codec = _motion_codec()
    arb = []
    for host,wire in _shard_rows(session, SE2, attempt - GAP_NS*2, until + GAP_NS*2, paths):
        msg = codec.decode(wire)
        values = (msg.x,msg.y,msg.yaw)
        _require(len(wire) == 49 and msg.schema_version == codec.SCHEMA_VERSION and msg.send_time_ns > 0
                 and all(map(math.isfinite, values)), "invalid_arbiter")
        arb.append((host,msg.send_time_ns,values))
    expected = (0., 0., move["yaw"])
    transitions = [i for i in range(1,len(arb)) if attempt <= arb[i][0] <= zero["host_mono_ns"] + ECHO_GRACE_NS
                   and same_velocity(arb[i][2], ZERO) and same_velocity(arb[i-1][2], expected)]
    _require(transitions and arb[transitions[0]-1][0] >= ref["host_mono_ns"], "missing_move_to_zero_echo")
    first = transitions[0]
    echo = arb[first]
    _require(echo[1] >= newest["board_ns"], "zero_before_control_imu")
    release = bisect.bisect_right(board, echo[1]) - 1
    _require(0 <= release < len(imu) - 1, "zero_clock_alignment")
    # Host receive clocks share the workstation, while message-clock stamps share the board.
    # For the same local time interval their elapsed times must agree within capture jitter.
    def clock_residual(host, stamp):
        return (echo[0] - host) - (echo[1] - stamp)

    residual = clock_residual(imu[release][0], board[release])
    _require(abs(residual) <= 20*MS and abs(clock_residual(newest["receive_mono_ns"], newest["board_ns"])) <= 20*MS,
             "zero_clock_alignment")
    last = next((i for i in range(first,len(arb)) if arb[i][1] >= board[-1]), None)
    _require(last is not None, "missing_arbiter_window")
    _continuous(arb[first-1:last+1], GAP_NS, GAP_NS, "arbiter_clock_discontinuity")
    _require(all(same_velocity(r[2], ZERO) for r in arb[first:last+1]), "subsequent_nonzero_arbiter")
    tail_alignment = (arb[last][0] - imu[-1][0]) - (arb[last][1] - board[-1])
    _require(abs(tail_alignment) <= 20 * MS, "tail_clock_alignment")
    boundary = board[-1] - WINDOW_NS
    i = bisect.bisect_right(board, boundary) - 1
    _require(0 <= release < i < len(imu)-1 and echo[1] <= boundary, "missing_imu_window")
    fraction = (boundary - board[i]) / (board[i+1]-board[i])
    start_angle = angles[i] + fraction * (angles[i+1]-angles[i])
    start_gyro = imu[i][3] + fraction * (imu[i+1][3]-imu[i][3])
    within = bisect.bisect_left(board, boundary)
    tail_angles = angles[within:]
    low, high = min(start_angle, min(tail_angles)), max(start_angle, max(tail_angles))
    span = high - low
    bias = ref["gyro_bias_rad_s"]
    gyro_peak = max(abs(start_gyro-bias), max(abs(r[3]-bias) for r in imu[within:]))
    tolerance = turn_profile(target).tolerance_deg
    span_limit, gyro_limit = settling_limits(tolerance)
    _require(span <= span_limit and gyro_peak <= gyro_limit, "tail_imu_not_still")
    median = statistics.median(tail_angles)
    hold = _hold_after_endpoint(meta["result"], board, angles, echo[1], target, tolerance, median)
    first_after_zero = bisect.bisect_left(board, echo[1])
    extreme = max if target > 0 else min
    peak_idx = extreme(range(first_after_zero, len(angles)), key=angles.__getitem__)
    sdk = None
    if decision:
        j = bisect.bisect_left(board, decision["board_ns"])
        if (j < len(board) and board[j] == decision["board_ns"] and board[j] <= echo[1]
            and abs(math.remainder(imu[j][2]-decision["yaw_rad"],math.tau)) < 1e-6
            and abs(imu[j][3]-decision["gyro_z_rad_s"]) < 1e-6):
            sdk = dict(board_ns=board[j], yaw_deg=angles[j], gyro_rad_s=imu[j][3],
                       checkpoints=_checkpoints(board, angles, board[j], median),
                       corrected_gyro_rad_s=imu[j][3]-bias, settled_minus_release_deg=median-angles[j])
    return dict(status="observed", run_uuid=meta["run_uuid"], target_yaw_deg=target,
                measured_yaw_deg=median, error_deg=median-target, reference_board_ns=board[0],
                gyro_bias_rad_s=bias, sdk_zero_host_ns=zero["host_mono_ns"],
                zero_echo_board_ns=echo[1], zero_echo_host_ns=echo[0], zero_echo_count=last-first+1,
                zero_clock_residual_ms=residual/MS, tail_clock_residual_ms=tail_alignment/MS,
                release_basis="last_native_imu_at_or_before_board_zero", release_board_ns=board[release],
                release_yaw_deg=angles[release], release_gyro_rad_s=imu[release][3],
                release_corrected_gyro_rad_s=imu[release][3]-bias, settled_minus_release_deg=median-angles[release],
                peak_yaw_deg=angles[peak_idx], peak_board_ns=board[peak_idx],
                settled_minus_peak_deg=median-angles[peak_idx],
                sdk_decision=sdk, hold=hold, window=dict(host_deadline_ns=until, start_board_ns=boundary,
                    end_board_ns=board[-1], end_host_ns=imu[-1][0], samples=len(tail_angles),
                    min_yaw_deg=low, max_yaw_deg=high,
                    within_tolerance=max(abs(low-target), abs(high-target)) <= tolerance + 1e-5,
                    heading_span_deg=span, peak_abs_corrected_gyro_rad_s=gyro_peak,
                    max_imu_gap_ms=max(b-a for a,b in zip(board[i:],board[i+1:])) / MS),
                source_files=[str(p.relative_to(session)) for p in dict.fromkeys(paths)])


def measure_settled_tail(trial, meta, target):
    """Return an independent physical observation without changing trial success or raw files."""
    try:
        return _measure(Path(trial).resolve(), meta, target)
    except _Unavailable as exc:
        report = dict(status="unavailable", reason=exc.args[0])
        if len(exc.args) == 2:
            report.update(exc.args[1])
        return report
    except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, RuntimeError,
            ImportError, AttributeError, struct.error, zlib.error) as exc:
        return dict(status="unavailable", reason="missing_or_invalid_evidence", detail=str(exc))
