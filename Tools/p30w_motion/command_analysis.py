"""Produce action-by-action measurements from a closed, read-only P30W recording."""

from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def save_report(path, value):
    stage = path.with_name("." + path.name + ".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def run_event(output, event, folder, urdf, interpreter, env):
    from command_events import load_window
    from joint_response import estimate_response

    window = load_window(output, event)
    if any(np.asarray(value).dtype.hasobject for value in window.values()):
        raise ValueError("窗口含不能安全导出的数据类型")
    np.savez_compressed(folder / "window.npz", **window)
    # Compute and persist the observed response before launching the independent model.
    response = estimate_response(window, event)
    save_report(folder / "response.json", response)
    sim_state = "not_eligible"
    reason = str(window.get("dynamics_reason", ""))
    if bool(window["dynamics_eligible"]):
        sim_dir = folder / "dynamics"
        command = [
            interpreter,
            "-B",
            str(HERE / "dynamics.py"),
            "--window",
            str(folder / "window.npz"),
            "--urdf",
            str(urdf),
            "--out",
            str(sim_dir),
        ]
        with (folder / "dynamics.log").open("w") as log:
            try:
                proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                log.write(str(exc) + "\n")
                sim_state, reason = "failed", str(exc)
            else:
                if proc.returncode == 0:
                    sim_state, reason = "compared", ""
                elif proc.returncode == 3:
                    sim_state, reason = "not_eligible", "see dynamics.log"
                else:
                    sim_state, reason = "failed", f"dynamics exited {proc.returncode}, see dynamics.log"
        if sim_state == "compared":
            with np.load(sim_dir / "sim.npz", allow_pickle=False) as simulation:
                trace = {k: simulation[k] for k in ("t_ns", "q", "dq", "joint_names")}
            response = estimate_response(window, event, sim=trace)
            save_report(folder / "response.json", response)
    return response, sim_state, reason


def analyze(session, prepared, output, urdf, model_hash, capture_hash, interpreter, env, options):
    from command_events import extract_events

    extracted = extract_events(session, prepared, output, **options)
    coverage = json.loads((prepared / "summary.json").read_text())
    save_report(output / "summary.json", {"status": "processing", "session": str(session)})
    folders = output / "events"
    folders.mkdir()
    sim_counts, real_counts = Counter(), Counter()
    count = 0
    delay_min = delay_max = None
    failures = []
    with (
        (output / "events.jsonl").open() as descriptors,
        (output / "latency.csv").open("x", newline="") as table,
    ):
        writer = csv.writer(table)
        writer.writerow(
            (
                "event",
                "joint",
                "command_ns",
                "real_status",
                "real_first_sample_ms",
                "real_lower_ms",
                "real_upper_ms",
                "channel",
                "sim_status",
                "sim_first_sample_ms",
                "sim_lower_ms",
                "sim_upper_ms",
                "partial_before",
                "partial_after",
            )
        )
        for line in descriptors:
            event = json.loads(line)
            number = event["id"]
            if not isinstance(number, str) or not number.isdecimal() or len(number) < 6:
                raise ValueError("非法的自动窗口编号")
            count += 1
            folder = folders / number
            folder.mkdir()
            try:
                response, sim_status, reason = run_event(output, event, folder, urdf, interpreter, env)
            except (OSError, ValueError, RuntimeError, KeyError, IndexError, EOFError) as exc:
                status = dict(event=number, status="failed", reason=str(exc))
                failures.append(number)
            else:
                sim_counts[sim_status] += 1
                if sim_status == "failed":
                    failures.append(number)
                status = dict(event=number, status="analyzed", simulation=sim_status, reason=reason)
                for joint in response["joints"]:
                    real = joint["real"]
                    sim = joint.get("sim") or {}
                    real_counts[real["status"]] += 1
                    lo, hi = real.get("interval_ms") or (None, None)
                    sim_lo, sim_hi = sim.get("interval_ms") or (None, None)
                    if real["status"] == "estimated":
                        ms = real["delay_ms"]
                        delay_min = min(delay_min, ms) if delay_min is not None else ms
                        delay_max = max(delay_max, ms) if delay_max is not None else ms
                    writer.writerow(
                        (
                            number,
                            joint["joint"],
                            joint.get("command_ns"),
                            real["status"],
                            real.get("delay_ms"),
                            lo,
                            hi,
                            real.get("channel"),
                            sim.get("status", sim_status),
                            sim.get("delay_ms"),
                            sim_lo,
                            sim_hi,
                            event["partial_before"],
                            event["partial_after"],
                        )
                    )
            status.update(partial_before=event["partial_before"], partial_after=event["partial_after"])
            save_report(folder / "status.json", status)
            table.flush()
    status = "complete" if count else "no_changes"
    if not extracted["comparable_target_pairs"]:
        status = "no_comparable_commands"
    save_report(
        output / "summary.json",
        dict(
            status="partial_failure" if failures else status,
            session=str(session),
            event_count=count,
            response_counts=dict(real_counts),
            simulation_counts=dict(sim_counts),
            failed_events=failures,
            window_options=options,
            topic_frames=coverage["topic_frames"],
            gap_counts=coverage["gaps"],
            comparable_target_pairs=extracted["comparable_target_pairs"],
            observed_first_sample_ms_range=[delay_min, delay_max] if delay_min is not None else None,
            unverified_tail=coverage["unverified_tail"],
            capture_urdf_sha256=capture_hash,
            comparison_urdf_sha256=model_hash,
            latency_clock="MIT board publication to measured joint feedback board publication",
        ),
    )
    print(
        f"MIT 变化窗口 {count} 个，实测轴响应 {real_counts['estimated']} 项，完成动力学对照 {sim_counts['compared']} 个。",
        output,
        flush=True,
    )
    if status == "no_comparable_commands":
        print("缺少可连续比较的 MIT 指令，见 gaps.jsonl 和各话题帧数。", file=sys.stderr)
    if delay_min is not None:
        print(
            f"实测指令发布至首个越阈反馈为 {delay_min:.3f}–{delay_max:.3f} ms，逐轴采样界限见 latency.csv。"
        )
    if failures:
        print("部分窗口分析失败，已保留原始报文，详情见对应的 status.json 和 dynamics.log。", file=sys.stderr)
    return 2 if failures or status == "no_comparable_commands" else 0
