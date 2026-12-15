"""F710 control transfer over a deterministic isolated transport."""
from contextlib import ExitStack, contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk as sdk


class VelocityOwnerTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("auto_velocity_owner"), "缺少可回读、自动恢复的 F710 速度控制权交接")
        import auto_velocity_owner as owner
        self.owner = owner
        sdk.load_vendor()
        from latentos.codec.Se2VelocityCommandData import Se2VelocityCommandData
        from latentos_sdk import CommandResult
        self.wire = Se2VelocityCommandData
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.session = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.clock = 100.
        self.callbacks = {}
        self.active = {"gamepad", "final"}
        self.bad = self.moving = None
        self.flags = set()
        self.calls = []
        self.group_ok = True
        self.group_checks = 0

        def check_group():
            self.group_checks += 1
            if not self.group_ok:
                raise RuntimeError("stand")

        def subscribe(topic, cb):
            name = "final" if topic == sdk.SELECTED else topic.rsplit("/", 1)[-1]
            self.callbacks[name] = cb
            return SimpleNamespace(undeclare=lambda: self.callbacks.pop(name))

        def toggle(on, opt):
            self.calls.append(on)
            if on:
                if "no_return" not in self.flags:
                    self.active.add("gamepad")
            elif "no_release" not in self.flags:
                self.active.discard("gamepad")
            if not on and "interrupt_disable" in self.flags:
                raise KeyboardInterrupt
            cmd = "ok:f710_enable" if on else "ok:f710_disable"
            return CommandResult(ok=True, accepted=True, completed=True, result_code=0,
                                 message=cmd, command_id="other" if not on and "wrong_id" in self.flags else opt.command_id)

        @contextmanager
        def fake_open(session):
            self.assertEqual(session, self.session)
            yield SimpleNamespace(client=SimpleNamespace(velocity_cls=self.wire, set_remote_velocity_control=toggle,
                  remote_velocity_control_channel=SimpleNamespace(full_key="latentos/main/cm/f710/vel_command"),
                  session=SimpleNamespace(declare_subscriber=subscribe)), check_alive=lambda **kwargs: None,
                  check_locomotion=check_group)
        stack.enter_context(patch.object(sdk, "open_controller", fake_open))
        stack.enter_context(patch.object(owner, "time", SimpleNamespace(
            monotonic_ns=lambda: round(self.clock * 1e9), time_ns=lambda: round((self.clock + 1234) * 1e9), sleep=self.sleep)))

    def emit(self, source):
        m = self.wire()
        m.fill_codec_metadata(round(self.clock * 1e9))
        m.yaw = .1 if self.moving == source else 0.
        self.callbacks[source](SimpleNamespace(payload=b"x" if self.bad == source else m.encode()))

    def sleep(self, seconds):
        for _ in range(4):
            self.clock += seconds / 4
            for source in self.active:
                self.emit(source)

    def test_observe_only_does_not_toggle_and_counts_competing_zero(self):
        r = self.owner.observe_candidates(self.session)
        self.assertTrue(Path(r["log"]).is_file())
        self.assertGreater(r["sources"]["gamepad"]["frames"], 2)
        self.assertEqual(r["sources"]["gamepad"]["nonzero"], 0)
        self.assertFalse(self.calls)

    def test_axis_group_must_be_verified_before_handover(self):
        self.group_ok = False
        with self.assertRaisesRegex(RuntimeError, "stand"):
            with self.owner.temporary_sdk_velocity(self.session, require_locomotion=True):
                self.fail("切组前不应借用")
        self.assertEqual(self.group_checks, 1)
        self.assertFalse(self.calls)

    def test_axis_no_borrow_even_centred_and_late_source(self):
        with self.assertRaisesRegex(RuntimeError, "F710"):
            with self.owner.temporary_sdk_velocity(self.session, allow_release=False):
                self.fail("手柄还在发布")
        self.active = {"final"}
        with self.assertRaisesRegex(RuntimeError, "gamepad"):
            with self.owner.temporary_sdk_velocity(self.session, allow_release=False) as check:
                check()
                self.clock += .01
                self.emit("gamepad")
                check()
        self.assertFalse(self.calls)

    def test_motion_exception_or_normal_exit_each_restore_once(self):
        for fail in (True, False):
            self.calls.clear()
            try:
                with self.owner.temporary_sdk_velocity(self.session) as check:
                    self.assertEqual(self.calls, [False])
                    check()
                    if fail:
                        raise ValueError("interrupted trial")
            except ValueError:
                if not fail:
                    raise
            self.assertEqual(self.calls, [False, True])

    def test_uncertain_disable_performs_one_restoration(self):
        for flag in ("wrong_id", "interrupt_disable", "no_release"):
            self.calls.clear()
            self.flags = {flag}
            with self.assertRaises((RuntimeError, KeyboardInterrupt)):
                with self.owner.temporary_sdk_velocity(self.session):
                    self.fail("未核验控制权却放行动作")
            self.assertEqual(self.calls, [False, True])

    def test_preexisting_candidates_stale_or_nonzero_block_switchover(self):
        for active, moving, invalid in [
            ({"final", "gamepad", "sdk"}, "sdk", None),
            ({"final", "gamepad", "sbus"}, None, None),
            ({"final", "gamepad"}, "gamepad", None),
            ({"gamepad"}, None, None),
            ({"final", "gamepad"}, None, "final"),
        ]:
            self.active, self.moving, self.bad = active, moving, invalid
            with self.assertRaises(RuntimeError):
                with self.owner.temporary_sdk_velocity(self.session):
                    self.fail("unsafe source admission")
            self.assertFalse(self.calls)

    def test_silent_gamepad_keeps_original_state_and_competitor_aborts(self):
        self.active = {"final"}
        with self.assertRaisesRegex(RuntimeError, "sbus"):
            with self.owner.temporary_sdk_velocity(self.session) as check:
                self.clock += .01
                self.emit("sbus")
                check()
        self.assertFalse(self.calls)

    def test_handback_requires_observed_stream_after_ack(self):
        self.flags = {"no_return"}
        with self.assertRaisesRegex(RuntimeError, "恢复"):
            with self.owner.temporary_sdk_velocity(self.session):
                pass
        self.assertEqual(self.calls, [False, True])
        records = [json.loads(l) for p in self.session.rglob("*.jsonl") for l in p.read_text().splitlines()]
        self.assertTrue(any("恢复" in str(row) for row in records))

    def test_restore_command_even_if_local_request_log_fails(self):
        original = self.owner.os.fsync
        disk_full = False

        def sync(fd):
            if disk_full:
                raise OSError("simulated log storage full")
            return original(fd)

        with patch.object(self.owner.os, "fsync", sync):
            with self.owner.temporary_sdk_velocity(self.session):
                disk_full = True
        self.assertEqual(self.calls, [False, True])

    def test_explicit_restore_reenables_manual_input_during_competing_motion(self):
        self.active = {"final", "sdk"}
        self.moving = "sdk"
        with self.assertRaisesRegex(RuntimeError, "恢复"):
            self.owner.restore_gamepad(self.session)
        self.assertEqual(self.calls, [True])
        self.assertIn("gamepad", self.active)

    def test_explicit_restore_is_enabled_only_and_observed(self):
        self.active = {"final"}
        r = self.owner.restore_gamepad(self.session)
        self.assertEqual(self.calls, [True])
        self.assertEqual(r["status"], "gamepad_restored")


if __name__ == "__main__":
    unittest.main()
