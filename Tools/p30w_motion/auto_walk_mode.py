"""通过当前 P30W 的原厂控制器，把稳定的站立组切到默认行走组。"""

from contextlib import ExitStack
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import threading
import time
import uuid

import auto_action_sdk as sdk
from auto_action_drive import FRESH_NS, ZERO, same_velocity


class _RawZero:
    """Inspect every arbiter frame, including overrides between the caller's state polls."""

    def __init__(self, codec):
        self.codec = codec
        self.lock = threading.Lock()
        self.first = self.last = self.last_board = None
        self.count = 0
        self.error = None

    def callback(self, sample):
        with self.lock:
            now = time.monotonic_ns()
            if self.error:
                return
            try:
                reader = io.BytesIO(bytes(sample.payload))
                row = self.codec.decode(reader)
                if (
                    reader.read(1)
                    or row.schema_version != row.SCHEMA_VERSION
                    or row.send_time_ns <= 0
                    or not same_velocity((row.x, row.y, row.yaw), ZERO)
                ):
                    raise ValueError("仲裁速度非零或帧格式无效")
                if self.last is not None and (
                    not 0 <= now - self.last <= FRESH_NS
                    or not 0 < row.send_time_ns - self.last_board <= FRESH_NS
                ):
                    raise ValueError("仲裁速度时序不连续")
            except Exception as exc:
                self.error = str(exc)
                return
            if self.first is None:
                self.first = now
            self.last, self.last_board = now, row.send_time_ns
            self.count += 1

    def duration_ns(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.last is None:
                return 0
            if not 0 <= time.monotonic_ns() - self.last <= FRESH_NS:
                raise RuntimeError("仲裁零速已过期")
            return self.last - self.first


def enter_default_walk(session, health):
    """Call under the station's single-motion lock. A transport timeout never retries a switch."""
    session = Path(session)
    command_id = uuid.uuid4().hex
    path = session / "姿态试验" / f"进入默认行走_{command_id}" / "events.jsonl"
    path.parent.mkdir(parents=True, mode=0o700)
    with path.open("x") as journal, ExitStack() as stack:

        def write(event, **fields):
            entry = dict(event=event, host_mono_ns=time.monotonic_ns(), host_unix_ns=time.time_ns(), **fields)
            journal.write(json.dumps(entry, ensure_ascii=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        try:
            health()
            ctl = stack.enter_context(sdk.open_controller(session))
            from latentos_sdk import CommandOptions

            zero = _RawZero(ctl.client.velocity_cls)
            sub = ctl.client.session.declare_subscriber(sdk.SELECTED, zero.callback)
            stack.callback(sub.undeclare)

            def query():
                ctl.check_alive()
                req = ctl.options_type(timeout_ms=800, request_id=uuid.uuid4().hex)
                state = ctl.client.query_motion_control_state(req)
                write("state", **asdict(state))
                if not state.ok or state.request_id != req.request_id:
                    raise RuntimeError("控制器状态回执无效")
                return state

            def settled(state, group):
                return (
                    state.current_group == group
                    and not state.is_transitioning
                    and state.target_group in ("", group)
                )

            def finish(status, policy):
                result = dict(
                    status=status,
                    current_group="locomotion",
                    requested_policy=policy,
                    log=str(path.resolve()),
                )
                write("finished", **result)
                return result

            state = query()
            if not (settled(state, "stand") or settled(state, "locomotion")):
                raise RuntimeError(
                    f"当前组 {state.current_group!r}、目标 {state.target_group!r} 或过渡状态不允许进入行走"
                )
            initial_group = state.current_group
            deadline = time.monotonic() + 2.0
            while zero.duration_ns() < 500_000_000:
                if time.monotonic() >= deadline:
                    raise RuntimeError("未观察到连续半秒新鲜的仲裁零速")
                time.sleep(0.05)
            health()
            if not settled(query(), initial_group):
                raise RuntimeError("零速核对期间姿态组发生变化")
            observed_ns = zero.duration_ns()
            write("zero_confirmed", duration_ns=observed_ns)
            if initial_group == "locomotion":
                return finish("already_locomotion", None)

            opts = CommandOptions(expected_group="stand", force=False, command_id=command_id, timeout_ms=1500)
            write(
                "send_attempt",
                command_id=command_id,
                expected_group="stand",
                target="locomotion",
                policy="default",
            )
            ctl.check_alive()
            zero.duration_ns()
            reply = ctl.client.switch_group("locomotion", "default", opts)
            write("switch_reply", **asdict(reply))
            if not (
                reply.ok and reply.accepted and reply.command_id == command_id and reply.result_code in (0, 1)
            ):
                raise RuntimeError(f"请求被拒绝或回执不确定：{reply.message}")
            deadline = time.monotonic() + 8
            stable_since = None
            while time.monotonic() < deadline:
                health()
                state = query()
                zero.duration_ns()
                if settled(state, "locomotion"):
                    if stable_since is None:
                        stable_since = time.monotonic()
                    elif time.monotonic() - stable_since >= 0.5:
                        return finish("switched", "default")
                else:
                    if state.current_group not in ("stand", "locomotion") or state.target_group not in (
                        "",
                        "stand",
                        "locomotion",
                    ):
                        raise RuntimeError("控制器正在切换到其他姿态")
                    stable_since = None
                time.sleep(0.1)
            raise RuntimeError("未确认行走组完成切换")
        except Exception as exc:
            write("error", detail=str(exc))
            raise RuntimeError(f"{exc}。记录 {path}") from exc
