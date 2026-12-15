"""Package one autonomous P30W trial on the capture workstation's monotonic clock."""

import bisect
from collections import Counter
import fcntl
import gzip
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import sys
import struct
import tempfile

from auto_action_drive import (
    ACTIONS,
    AXIS_ACTIONS,
    ECHO_GRACE_NS,
    PERIOD_NS,
    TOLERANCE,
    ZERO,
    same_velocity,
)
from auto_axis_evidence import axis_evidence
from auto_action_turn import recorded_turn_rates, turn_degrees, turn_profile
from capture import DEFAULT_SDK, SE2
from 分动作采集 import export_action

# Same 100 ms command continuity limit as p30w_motion.prepare.
GAP_NS = 100_000_000


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _first_host(shard):
    with gzip.open(shard, "rb") as f:
        return json.loads(f.readline())[1]


def _motion_codec():
    sys.path.insert(0, str(Path(os.environ.get("P30_SDK", DEFAULT_SDK)).expanduser()))
    try:
        return import_module(
            "latentos.codec.Se2VelocityCommandData"
        ).Se2VelocityCommandData
    finally:
        sys.path.pop(0)


def _arbitration(session, start, end, out):
    """Read exactly [start,end). Keep invalid original payloads and explicit receipt gaps."""
    shards = sorted((session / "raw").glob("*.jsonl.gz"))
    left = max(0, bisect.bisect_right(shards, start, key=_first_host) - 1)
    codec = _motion_codec()
    found = invalid = nonzero = 0
    issues = Counter()
    first = previous = None
    watermark = None
    with (
        gzip.open(out / "arbitrated_se2.jsonl.gz", "wt", compresslevel=1) as data,
        (out / "arbitration_gaps.jsonl").open("x") as gaps,
    ):

        def gap(kind, **detail):
            issues[kind] += 1
            gaps.write(json.dumps(dict(kind=kind, **detail)) + "\n")

        for path in shards[left:]:
            with gzip.open(path, "rb") as rows:
                for n, line in enumerate(rows, 1):
                    wall, host, topic, wire = json.loads(line)
                    watermark = host
                    if host >= end:
                        break
                    if host < start or topic != SE2:
                        continue
                    rec = dict(
                        topic=topic,
                        host_unix_ns=wall,
                        host_mono_ns=host,
                        wire_hex=wire,
                        shard=path.name,
                        line_1based=n,
                    )
                    found += 1
                    try:
                        payload = bytes.fromhex(wire)
                        msg = codec.decode(payload)
                        if (
                            len(payload) != 49
                            or msg.schema_version != codec.SCHEMA_VERSION
                            or msg.send_time_ns <= 0
                            or not all(map(math.isfinite, (msg.x, msg.y, msg.yaw)))
                        ):
                            raise ValueError("invalid schema, stamp, or velocity")
                    except (ValueError, TypeError, EOFError, struct.error) as exc:
                        rec["decode_error"] = str(exc)
                        invalid += 1
                        gap("invalid_se2", host_mono_ns=host)
                    else:
                        board = msg.send_time_ns
                        rec.update(send_time_ns=board, x=msg.x, y=msg.y, yaw=msg.yaw)
                        nonzero += int(any((msg.x, msg.y, msg.yaw)))
                        if first is None:
                            first = host
                        if previous:
                            dh, db = host - previous[0], board - previous[1]
                            if not 0 <= dh <= GAP_NS or not 0 < db <= GAP_NS:
                                gap(
                                    "sample_interval",
                                    host_mono_ns=host,
                                    host_dt_ns=dh,
                                    board_dt_ns=db,
                                )
                        previous = host, board
                    data.write(
                        json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n"
                    )
            if watermark is not None and watermark >= end:
                break
        covered = watermark is not None and watermark >= end
        if not covered:
            if _json(session / "capture.json")["state"] == "recording":
                return {"status": "pending", "reason": "等待主场仲裁指令分片封口"}
            gap("raw_ends_before_window", last_sealed_host_ns=watermark)
        if first is None:
            gap("no_valid_arbitrated_velocity")
        else:
            if first - start > GAP_NS or end - previous[0] > GAP_NS:
                gap(
                    "arbitration_boundary",
                    first_host_ns=first,
                    last_host_ns=previous[0],
                )
        events = session / "events.jsonl"
        if not events.is_file():
            gap("missing_parent_event_log")
        else:
            with events.open() as journal:
                for line in journal:
                    if not line.endswith("\n"):
                        break
                    event = json.loads(line)
                    kind = event["event"]
                    if kind not in {
                        "queue_loss",
                        "topic_silent",
                        "topic_resumed",
                        "transport_down",
                    }:
                        continue
                    if event.get("topic") not in (None, SE2):
                        continue
                    t = event["host_mono_ns"]
                    lo = event.get("gap_start_mono_ns", event.get("first_mono_ns", t))
                    hi = event.get("gap_end_mono_ns", event.get("last_mono_ns", t))
                    if lo < end and hi >= start:
                        gap("parent_event", parent_event=event)

    valid = found - invalid
    return dict(
        status="incomplete" if issues else "exported",
        topic=SE2,
        samples=found,
        valid=valid,
        invalid=invalid,
        nonzero=nonzero,
        zero_only=found > 0 and valid == found and not nonzero,
        first_host_ns=first,
        last_host_ns=previous[0] if previous else None,
        gap_limit_ns=GAP_NS,
        gap_count=sum(issues.values()),
        issues=dict(issues),
        file="arbitrated_se2.jsonl.gz",
        gap_file="arbitration_gaps.jsonl",
    )


def _commands(path, start, end, action=None):
    is_turn = turn_degrees(action) is not None
    summary = Counter(sent=0, nonzero_sent=0, send_errors=0, invalid=0)
    digest = None
    move = None
    first_stop_attempt = end
    if path.is_file():
        digest = hashlib.sha256()
        pending = {}
        with path.open("rb") as rows:
            for line in rows:
                digest.update(line)
                try:
                    if not line.endswith(b"\n"):
                        raise ValueError("unfinished journal line")
                    row = json.loads(line)
                    event = row["event"]
                    if event not in {"sent", "send_attempt", "send_error"}:
                        continue
                    seq = row["seq"]
                    if not isinstance(seq, int) or seq < 1:
                        raise ValueError("invalid send sequence")
                    if event == "send_attempt":
                        if seq in pending:
                            raise ValueError("duplicate pending send")
                        pending[seq] = row
                        if row.get("phase") in ("post", "abort") and move is not None:
                            first_stop_attempt = min(
                                first_stop_attempt, row["host_mono_ns"]
                            )
                        continue
                    if seq not in pending:
                        raise ValueError("send outcome without matching attempt")
                    attempt = pending.pop(seq)
                    if event == "send_error":
                        summary["send_errors"] += 1
                    else:
                        values = [row[k] for k in ("x", "y", "yaw")]
                        if not (
                            start <= row["host_mono_ns"] < end
                            and all(map(math.isfinite, values))
                        ):
                            raise ValueError("invalid command sample")
                        stamp = row["host_mono_ns"]
                        if (
                            any(
                                row[k] != attempt[k] for k in ("phase", "x", "y", "yaw")
                            )
                            or not start <= attempt["host_mono_ns"] <= stamp
                        ):
                            raise ValueError("inconsistent send attempt and outcome")
                        if row["phase"] == "move":
                            if move is None:
                                move = dict(
                                    target=values,
                                    first_sent_ns=stamp,
                                    last_sent_ns=stamp,
                                )
                            if not move["last_sent_ns"] <= stamp < first_stop_attempt:
                                raise ValueError("unexpected move-phase time")
                            if is_turn:
                                stages = move.setdefault("stages", [])
                                if not stages or not same_velocity(
                                    values, stages[-1]["target"]
                                ):
                                    if stages:
                                        stages[-1]["window_end_ns"] = min(
                                            attempt["host_mono_ns"],
                                            stages[-1]["last_sent_ns"] + PERIOD_NS,
                                        )
                                    stages.append(
                                        dict(
                                            target=values,
                                            first_sent_ns=stamp,
                                            last_sent_ns=stamp,
                                        )
                                    )
                                stages[-1]["last_sent_ns"] = stamp
                            elif not same_velocity(values, move["target"]):
                                raise ValueError("unexpected move-phase target")
                            move["last_sent_ns"] = stamp
                        summary["sent"] += 1
                        summary["nonzero_sent"] += int(any(values))
                except (KeyError, TypeError, ValueError):
                    summary["invalid"] += 1
        summary["invalid"] += len(pending)
    if move is not None:
        move["window_end_ns"] = min(
            first_stop_attempt, move["last_sent_ns"] + PERIOD_NS, end
        )
        if "stages" in move:
            move["stages"][-1]["window_end_ns"] = move["window_end_ns"]
    return dict(summary, move=move, sha256=digest.hexdigest() if digest else None)


def _move_evidence(readback, move, action, *, expected_turn_rates=None):
    degrees = turn_degrees(action)
    if degrees is not None and move is not None:
        stages = move.get("stages", [])
        result = dict(stages=[], matched=0, conflicting=0, issues=[])
        if expected_turn_rates is None:
            expected_turn_rates = turn_profile(degrees).rates
        expected = [(0, 0, rate) for rate in expected_turn_rates]
        if len(stages) != len(expected) or any(
            not same_velocity(stage["target"], target)
            for stage, target in zip(stages, expected)
        ):
            result["issues"].append("unexpected_turn_speed_sequence")
        prior = ZERO
        for stage in stages:
            observed = _constant_evidence(readback, stage, None, prior)
            prior = stage["target"]
            result["stages"].append(observed)
            result["matched"] += observed["matched"]
            result["conflicting"] += observed["conflicting"]
            result["issues"].extend(observed["issues"])
        return result
    return _constant_evidence(readback, move, action, ZERO)


def _turn_stop_receipts(readback, end):
    # The controller requires a half-second stable dwell. Check the last 400 ms
    # independently in the full-rate arbiter capture, allowing for the two observers' receive times.
    lo = end - 400_000_000
    stamps = []
    conflicts = 0
    with gzip.open(readback, "rt") as samples:
        for line in samples:
            row = json.loads(line)
            if lo <= row["host_mono_ns"] < end:
                stamps.append(row["host_mono_ns"])
                if "decode_error" in row or not same_velocity(
                    (row["x"], row["y"], row["yaw"]), ZERO
                ):
                    conflicts += 1
    times = [lo, *stamps, end]
    verified = bool(
        stamps
        and not conflicts
        and all(0 <= b - a <= GAP_NS for a, b in zip(times, times[1:]))
    )
    return dict(
        verified=verified,
        samples=len(stamps),
        conflicting=conflicts,
        host_window_ns=[lo, end],
    )


def _constant_evidence(readback, move, action, prior):
    """Compare actual arbiter receipts on the same host clock as successful move sends."""
    result = dict(
        samples=0,
        matched=0,
        conflicting=0,
        initial_zero=0,
        zero_after_match=0,
        target=None,
        host_window_ns=None,
        component_tolerance=TOLERANCE,
        issues=[],
    )
    issues = result["issues"]
    if move is None:
        issues.append("missing_successful_move_send")
        return result
    expected = move["target"]
    lo, hi = move["first_sent_ns"], move["window_end_ns"]
    result.update(target=expected, host_window_ns=[lo, hi])
    if same_velocity(expected, ZERO) or (
        action in ACTIONS and not same_velocity(expected, ACTIONS[action])
    ):
        issues.append("sent_target_disagrees_with_action")
    with gzip.open(readback, "rt") as samples:
        for line in samples:
            row = json.loads(line)
            t = row["host_mono_ns"]
            if not lo <= t < hi or "decode_error" in row:
                continue
            result["samples"] += 1
            observed = (row["x"], row["y"], row["yaw"])
            if same_velocity(observed, expected):
                if not result["matched"] and t - lo >= ECHO_GRACE_NS:
                    issues.append("first_matching_receipt_late")
                result["matched"] += 1
            elif (
                not result["matched"]
                and t - lo < ECHO_GRACE_NS
                and not same_velocity(prior, ZERO)
                and same_velocity(observed, prior)
            ):
                result["previous_target_during_transition"] = (
                    result.get("previous_target_during_transition", 0) + 1
                )
            elif same_velocity(observed, ZERO) and same_velocity(prior, ZERO):
                key = "zero_after_match" if result["matched"] else "initial_zero"
                result[key] += 1
            else:
                result["conflicting"] += 1
    if not result["matched"]:
        issues.append("no_in_window_3axis_match")
    if result["conflicting"] or result["zero_after_match"]:
        issues.append("arbitrated_velocity_diverged")
    return result


def export_trial(session: Path, trial: Path) -> dict:
    """Idempotently publish one action's evidence under trial/data; pending can be retried."""
    session, trial = Path(session).resolve(), Path(trial).resolve()
    info = _json(trial / "trial.json")
    meta = _json(session / "session.json")
    if not meta.get("capture_id") or meta["capture_id"] != info["capture_id"]:
        raise ValueError("动作与主场采集 ID 不一致")
    rel = Path(info["source"])
    source = (session / rel).resolve()
    if rel.is_absolute() or not source.is_relative_to(session):
        raise ValueError("遥测来源必须位于本场内")
    source_meta = meta if source == session else _json(source / "session.json")
    if source != session and source_meta.get("parent_capture_id") != meta["capture_id"]:
        raise ValueError("遥测子场次与主场采集 ID 不一致")
    if (
        "source_capture_id" in info
        and info["source_capture_id"] != source_meta["capture_id"]
    ):
        raise ValueError("动作所用遥测源的采集 ID 已改变")
    if info.get("end_ns") is None or info.get("execution_status") == "running":
        return dict(status="pending", reason="等待动作结束")
    start, end = info["start_ns"], info["end_ns"]
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end:
        raise ValueError("动作起止单调时间无效")
    identity = dict(
        capture_id=meta["capture_id"],
        run_uuid=info.get("run_uuid"),
        name=info["name"],
        source=str(rel),
        start_ns=start,
        end_ns=end,
        execution_status=info["execution_status"],
    )
    degrees = turn_degrees(info.get("action"))
    planned_rates = None
    if degrees is not None:
        try:
            planned_rates = recorded_turn_rates(degrees, info.get("schedule"))
        except ValueError:
            planned_rates = ()
    out = trial / "data"
    with (trial / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            existing = _json(out / "export.json")
            if "turn_schedule_rates_rad_s" in existing and list(planned_rates or ()) != existing["turn_schedule_rates_rad_s"]:
                raise ValueError("原始转向速度计划已变化，不能复用现有导出")
            if any(existing.get(k) != v for k, v in identity.items()):
                raise FileExistsError(f"动作输出已存在且元数据不同：{out}")
            if (
                _commands(trial / "commands.jsonl", start, end, info.get("action"))
                != existing["sent"]
            ):
                raise ValueError("原始下发日志已变化，不能复用现有导出")
            for name, size in existing["files_bytes"].items():
                if not (out / name).is_file() or (out / name).stat().st_size != size:
                    raise ValueError(f"现有导出文件缺失或大小变化：{out / name}")
            if info.get("action") in AXIS_ACTIONS or "axis_check" in existing:
                from auto_axis_summary import digest
                check = axis_evidence(out / "arbitrated_se2.jsonl.gz", trial / "commands.jsonl", info)
                if (info.get("action") not in AXIS_ACTIONS
                        or check != existing.get("axis_check")
                        or digest(out / "raw.jsonl.gz") != existing.get("axis_raw_sha256")
                        or (check["issues"] and existing["status"] == "exported")):
                    raise ValueError("纯平移计划或原始证据已变更，不能复用现有导出")
            if degrees is not None:
                from auto_turn_replay import recheck_sealed_turn
                return recheck_sealed_turn(trial, info, existing, degrees)
            return existing

        with tempfile.TemporaryDirectory(dir=trial, prefix=".export-") as tmp:
            work = Path(tmp)
            arb = _arbitration(session, start, end, work)
            if arb["status"] == "pending":
                return arb
            data = work / "data"
            telemetry = export_action(session, info["name"], start, end, source, data)
            if telemetry["status"] == "pending":
                return telemetry
            for key in ("file", "gap_file"):
                (work / arb[key]).rename(data / arb[key])
            sent = _commands(trial / "commands.jsonl", start, end, info.get("action"))
            evidence = _move_evidence(
                data / arb["file"], sent["move"], info.get("action"), expected_turn_rates=planned_rates
            )
            axis = None
            if info.get("action") in AXIS_ACTIONS:
                axis = axis_evidence(data / arb["file"], trial / "commands.jsonl", info)
                evidence["issues"].extend(axis["issues"])
            angle_report = None
            if degrees is not None:
                if not planned_rates:
                    evidence["issues"].append("invalid_recorded_turn_schedule")
                from auto_turn_replay import verify_turn_angle

                result = info.get("result", {})
                stopped_at = result.get("end_mono_ns", end)
                if type(stopped_at) is not int or not start <= stopped_at <= end:
                    evidence["issues"].append("invalid_turn_end_time")
                    stopped_at = end
                stop = _turn_stop_receipts(data / arb["file"], stopped_at)
                evidence["final_zero"] = stop
                if not stop["verified"]:
                    evidence["issues"].append("missing_final_arbitrated_zero")
                angle_report = verify_turn_angle(
                    data / "raw.jsonl.gz", result, expected_target_deg=degrees, journal_path=trial / "commands.jsonl",
                    expected_schedule=info.get("schedule") or {},
                )
                planned = info.get("target", {})
                if (planned.get("relative_yaw_deg"), planned.get("tolerance_deg")) != (
                    degrees, turn_profile(degrees).tolerance_deg
                ):
                    evidence["issues"].append("turn_target_metadata_mismatch")
            good = (
                (angle_report is None or angle_report["status"] == "verified")
                and not evidence["issues"]
                and telemetry["status"] == "exported"
                and arb["status"] == "exported"
                and arb["nonzero"]
                and sent["nonzero_sent"]
                and not sent["invalid"]
                and not sent["send_errors"]
                and info["execution_status"] == "finished"
            )
            report = dict(
                identity,
                status="exported" if good else "incomplete",
                telemetry_status=telemetry["status"],
                telemetry_manifest="manifest.json",
                command_log="../commands.jsonl",
                sent=sent,
                arbitrated=arb,
                move_evidence=evidence,
                time_basis="host_monotonic_ns_[start,end)",
                files_bytes={
                    p.name: p.stat().st_size for p in data.iterdir() if p.is_file()
                },
            )
            if axis is not None:
                from auto_axis_summary import digest
                report["axis_check"] = axis
                report["axis_raw_sha256"] = digest(data / "raw.jsonl.gz")
                if good:
                    from auto_axis_response import axis_response
                    report["axis_response"] = axis_response(data / "raw.jsonl.gz", data / arb["file"], info)
            if angle_report is not None:
                report["turn_angle"] = angle_report
                report["turn_schedule_rates_rad_s"] = list(planned_rates)
            (data / "export.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n"
            )
            data.rename(out)
            return report
