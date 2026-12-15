#!/usr/bin/python3 -B
"""Subscribe to MC debug velocities and status on the active capture's pinned tunnel."""
import argparse
from contextlib import ExitStack
import gzip
import io
import json
import math
from pathlib import Path
import struct
import threading
import time
import uuid

import auto_action_sdk as sdk

TOPICS = {"raw": "latentos/main/mc/debug_se2_velocity_raw",
          "smoothed": "latentos/main/mc/debug_se2_velocity_smoothed",
          "status": "latentos/main/mc/status"}


def record(session, seconds):
    if not 1 <= seconds <= 120:
        raise ValueError("只读速度采样时长须为 1 至 120 秒")
    sdk.load_vendor()
    import zenoh
    from latentos.codec import Se2VelocityCommandData, StatusSnapshot

    folder = session / "速度仲裁只读诊断"
    folder.mkdir(exist_ok=True)
    target = folder / f"原始与平滑速度_{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    target.mkdir(mode=0o700)
    counts = dict.fromkeys(TOPICS, 0)
    dropped = dict.fromkeys(TOPICS, 0)
    invalid = dict.fromkeys(TOPICS, 0)
    lock = threading.Lock()
    errors = []
    summary = dict(session=str(session.resolve()), topics=TOPICS, seconds=seconds,
                   capture_id=json.loads((session/"session.json").read_text())["capture_id"],
                   telemetry_reference="试次目录/data/raw.jsonl.gz", time_basis="board_ns = codec.send_time_ns; host_mono_ns = host callback monotonic")
    try:
        with sdk.verified_endpoint(session) as (endpoint, alive), ExitStack() as stack:
            config = {"mode": "client", "connect": {"endpoints": ["tcp/"+endpoint], "timeout_ms": 1200, "exit_on_failure": True},
                      "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}}, "transport": {"shared_memory": {"enabled": False}}}
            transport = stack.enter_context(zenoh.open(zenoh.Config.from_json5(json.dumps(config))))
            out = stack.enter_context(gzip.open(target/"frames.jsonl.gz", "xt", encoding="utf-8", compresslevel=1))

            def receive(name, packet):
                with lock:
                    host = time.monotonic_ns()
                    if errors or counts[name] >= (seconds + 1) * (600 if name != "status" else 10):
                        dropped[name] += 1
                        return
                    wire = bytes(packet.payload)
                    row = dict(host_mono_ns=host, source=name)
                    try:
                        if len(wire) > (16384 if name == "status" else 128):
                            raise ValueError("oversize")
                        row["wire_hex"] = wire.hex()
                        stream = io.BytesIO(wire)
                        cls = StatusSnapshot if name == "status" else Se2VelocityCommandData
                        value = cls.decode(stream)
                        if stream.read(1) or value.send_time_ns <= 0 or value.schema_version != cls.SCHEMA_VERSION:
                            raise ValueError("invalid header or clock")
                        row["board_ns"] = value.send_time_ns
                        if name == "status":
                            row.update(current_group=value.current_group, target_group=value.target_group,
                                       is_transitioning=value.is_transitioning)
                        else:
                            if not all(map(math.isfinite, (value.x, value.y, value.yaw))):
                                raise ValueError("invalid velocity")
                            row.update(x=value.x, y=value.y, yaw=value.yaw)
                    except (ValueError, TypeError, AttributeError, IndexError, OverflowError, EOFError, struct.error) as exc:
                        invalid[name] += 1
                        row["decode_error"] = str(exc)
                    try:
                        out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n")
                        counts[name] += 1
                    except Exception as exc:
                        if not errors:
                            errors.append(str(exc))

            for name, topic in TOPICS.items():
                sub = transport.declare_subscriber(topic, lambda p, n=name: receive(n, p))
                stack.callback(sub.undeclare)
            start = time.monotonic()
            summary["start_host_mono_ns"] = time.monotonic_ns()
            print(target, flush=True)
            while time.monotonic() - start < seconds:
                alive()
                if transport.is_closed() or not list(transport.info.transports()):
                    raise RuntimeError("订阅连接断开")
                if errors:
                    raise OSError(errors[0])
                time.sleep(.1)
    except BaseException as exc:
        summary["error"] = str(exc) or type(exc).__name__
        raise
    finally:
        summary.update(end_host_mono_ns=time.monotonic_ns(), counts=counts, invalid=invalid, dropped=dropped,
                       issues=errors, all_sources_received=all(counts.values()))
        with (target/"manifest.json").open("x") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    record(args.session, args.seconds)
