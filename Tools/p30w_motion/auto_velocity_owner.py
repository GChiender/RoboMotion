"""Observe P30W velocity candidates and temporarily borrow only the F710 velocity channel."""
from collections import deque
from contextlib import contextmanager, ExitStack
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import uuid

import auto_action_sdk as sdk
from auto_action_drive import FRESH_NS, same_velocity, ZERO

# P30W-C0-HW0D3 cmd_arbiter.yaml specifies a 0.5 s expiry for every source.
OBSERVE_NS = 1_000_000_000
EXPIRY_NS = 500_000_000
TOPICS = {name: "latentos/mc/cmd_candidate/" + name for name in ("sbus", "mavlink", "gamepad", "sdk")}
TOPICS["final"] = sdk.SELECTED
SERVICE = "latentos/main/cm/f710/vel_command"


class _Monitor:
    def __init__(self, controller, stack, journal):
        self.controller = controller
        self.journal = journal
        self.restoring = False
        self.journal_error = None
        self.lock = threading.Lock()
        self.rows = {key: deque(maxlen=2048) for key in TOPICS}
        self.last_board = dict.fromkeys(TOPICS, 0)
        for source, topic in TOPICS.items():
            sub = controller.client.session.declare_subscriber(
                topic, lambda packet, key=source: self.receive(key, packet))
            stack.callback(sub.undeclare)

    def receive(self, source, packet):
        with self.lock:
            stamp = time.monotonic_ns()
            try:
                stream = io.BytesIO(bytes(packet.payload))
                row = self.controller.client.velocity_cls.decode(stream)
                values = (row.x, row.y, row.yaw)
                if (stream.read(1) or row.schema_version != row.SCHEMA_VERSION
                        or row.send_time_ns <= self.last_board[source] or not all(map(math.isfinite, values))):
                    raise ValueError("invalid velocity frame")
                self.last_board[source] = row.send_time_ns
            except (AttributeError, TypeError, ValueError, struct.error):
                values = None
            self.rows[source].append((stamp, values))

    def log(self, event, **fields):
        entry = dict(event=event, host_mono_ns=time.monotonic_ns(), host_unix_ns=time.time_ns(), **fields)
        try:
            self.journal.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            self.journal.flush()
            os.fsync(self.journal.fileno())
        except OSError as exc:
            if not self.restoring:
                raise
            if self.journal_error is None:
                self.journal_error = str(exc)
                print(f"F710 恢复日志写入失败，继续请求并核验恢复：{exc}", file=sys.stderr)

    def window(self, phase, *, since=None):
        start = time.monotonic_ns()
        if since is None:
            since = start
        while time.monotonic_ns() - start < OBSERVE_NS:
            self.controller.check_alive()
            time.sleep(.025)
        self.controller.check_alive()
        with self.lock:
            end = time.monotonic_ns()
            stats = {}
            for key, rows in self.rows.items():
                if len(rows) == rows.maxlen and rows[0][0] >= since:
                    raise RuntimeError("速度候选采样溢出")
                segment = [(t, v) for t, v in rows if since <= t <= end]
                times = [since, *(t for t, v in segment if v is not None), end]
                stats[key] = dict(
                    frames=len(segment), invalid=sum(v is None for _, v in segment),
                    nonzero=sum(v is not None and not same_velocity(v, ZERO) for _, v in segment),
                    max_gap_ms=max(b - a for a, b in zip(times, times[1:])) / 1e6,
                    last_mono_ns=segment[-1][0] if segment else None,
                )
        result = dict(start_mono_ns=since, end_mono_ns=end, sources=stats, log=self.journal.name)
        self.log(phase, **result)
        return result

    def guard(self, since):
        self.controller.check_alive()
        with self.lock:
            for name in ("sbus", "mavlink", "gamepad"):
                if self.rows[name] and self.rows[name][-1][0] >= since:
                    raise RuntimeError(f"动作期间出现更高优先级速度候选 {name}")

    def request(self, enabled):
        from latentos_sdk import CommandOptions

        client = self.controller.client
        if client.remote_velocity_control_channel.full_key != SERVICE:
            raise RuntimeError("原厂 F710 速度请求通道不匹配")
        command = "f710_enable" if enabled else "f710_disable"
        opts = CommandOptions(timeout_ms=1000, command_id=uuid.uuid4().hex)
        self.log("request", command=command, command_id=opts.command_id)
        self.controller.check_alive(require_recorder=not enabled)
        reply = client.set_remote_velocity_control(enabled, opts)
        self.log("reply", command=command, command_id=reply.command_id, message=reply.message,
                 ok=reply.ok, accepted=reply.accepted, completed=reply.completed, result_code=reply.result_code)
        if not (reply.ok and reply.accepted and reply.completed and reply.result_code == 0
                and reply.command_id == opts.command_id and reply.message == "ok:" + command):
            raise RuntimeError(f"{command} 原厂回执未确认：{reply.message}")


@contextmanager
def _monitor(session):
    directory = Path(session) / "速度控制权"
    directory.mkdir(exist_ok=True)
    path = directory / f"速度控制权_{time.time_ns()}_{uuid.uuid4().hex[:8]}.jsonl"
    with path.open("x") as journal, ExitStack() as stack:
        ctl = stack.enter_context(sdk.open_controller(session))
        monitor = _Monitor(ctl, stack, journal)
        try:
            yield monitor
        except BaseException as exc:
            monitor.log("error", detail=str(exc), type=type(exc).__name__)
            raise


def observe_candidates(session):
    """Subscribe without sending velocity, changing group or switching control ownership."""
    with _monitor(session) as monitor:
        return monitor.window("observe")


def _quiet(report):
    for name, stat in report["sources"].items():
        if stat["invalid"] or stat["nonzero"]:
            raise RuntimeError(f"{name} 出现无效帧或非零速度")
    _continuous(report, "final")


def _continuous(report, name):
    stat = report["sources"][name]
    if stat["frames"] < 2 or stat["max_gap_ms"] > FRESH_NS / 1e6:
        raise RuntimeError(f"{name} 未持续回读新鲜速度")


def _other_candidates_silent(report):
    for name in ("sbus", "mavlink", "sdk"):
        if report["sources"][name]["frames"]:
            raise RuntimeError(f"已有速度候选 {name} 正在发布")


def _restore(monitor):
    monitor.restoring = True
    try:
        monitor.request(True)
        observed = monitor.window("restore_readback")
        _quiet(observed)
        _continuous(observed, "gamepad")
    except BaseException as exc:
        raise RuntimeError(f"F710 速度控制恢复未验证。摇杆回中后检查 --velocity-sources 或使用 --restore-gamepad。{exc}") from exc
    monitor.log("gamepad_restored")
    return dict(status="gamepad_restored", log=monitor.journal.name, journal_error=monitor.journal_error)


def restore_gamepad(session):
    """Explicit, enabled-only recovery. The operator keeps the physical stick centred."""
    with _monitor(session) as monitor:
        # A currently active SDK publisher must not prevent manual input being restored.
        return _restore(monitor)


@contextmanager
def temporary_sdk_velocity(session, *, allow_release=True, require_locomotion=False):
    """Use only under the shared motion lock, with a centred F710 and an independent stop."""
    with _monitor(session) as monitor:
        if require_locomotion:
            monitor.controller.check_locomotion()
        before = monitor.window("before")
        _quiet(before)
        _other_candidates_silent(before)
        if not before["sources"]["gamepad"]["frames"]:
            # No observed F710 producer; keep its previous setting.
            yield lambda: monitor.guard(before["end_mono_ns"])
            return
        if not allow_release:
            raise RuntimeError("F710 仍在发布速度候选，未借用控制权，本次不发送。")
        _continuous(before, "gamepad")
        try:
            attempt_ns = before["end_mono_ns"]
            monitor.request(False)
            after = monitor.window("release_readback", since=attempt_ns)
            _quiet(after)
            _other_candidates_silent(after)
            gamepad_last = after["sources"]["gamepad"]["last_mono_ns"] or attempt_ns
            if after["end_mono_ns"] - gamepad_last <= EXPIRY_NS:
                raise RuntimeError("F710 仍在发布速度候选，未释放控制权")
            def check_owner():
                monitor.guard(after["end_mono_ns"])
            check_owner()
            yield check_owner
        finally:
            # Request can reach the device even when the reply is interrupted or lost.
            _restore(monitor)
