"""Exercise a single group request with an isolated SDK and a deterministic raw arbiter stream."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk as sdk


class WalkModeTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("auto_walk_mode"), "命令行缺少原厂行走组入口")
        import auto_walk_mode

        self.mod = auto_walk_mode
        sdk.load_vendor()
        from latentos_sdk import CommandResult, MotionControlState, QueryOptions
        from latentos.codec.Se2VelocityCommandData import Se2VelocityCommandData
        from types import SimpleNamespace

        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.now = 100.0
        self.group = self.target = "stand"
        self.bad_id = self.busy = self.no_echo = self.brief = self.drop_after = False
        self.denied = self.timeout = self.bad_command_id = self.never_settles = False
        self.needs_health = False
        self.calls = []
        self.subscriber = None
        self.query_times = []

        def query(opt):
            self.query_times.append(self.now)
            return MotionControlState(
                ok=True,
                request_id="mismatch" if self.bad_id else opt.request_id,
                current_group=self.group,
                target_group=self.target,
                is_transitioning=self.busy,
            )

        def switch(dest, policy, options):
            self.calls.append((dest, policy, options))
            if not self.denied and not self.timeout:
                self.target = dest
                if not self.never_settles:
                    self.group = dest
            return CommandResult(
                ok=not self.timeout,
                accepted=not self.denied and not self.timeout,
                result_code=1 if not self.denied else 2,
                operation_state=1,
                command_id="mismatch" if self.bad_command_id else options.command_id,
            )

        def subscribe(topic, cb):
            self.assertEqual(topic, sdk.SELECTED)
            self.subscriber = cb
            return SimpleNamespace(undeclare=lambda: None)

        def sleep(t):
            start = self.now
            for n in range(1, 6):
                self.now = start + t * n / 5
                if self.subscriber and not self.no_echo and not (self.calls and self.drop_after):
                    m = Se2VelocityCommandData()
                    m.fill_codec_metadata(int(self.now * 1e9))
                    m.x = 0.2 if self.brief and n == 3 else 0
                    self.subscriber(SimpleNamespace(payload=m.encode()))

        self.clock = SimpleNamespace(
            monotonic=lambda: self.now,
            monotonic_ns=lambda: int(self.now * 1e9),
            time_ns=lambda: int((self.now + 1000) * 1e9),
            sleep=sleep,
        )
        self.ctrl = SimpleNamespace(
            client=SimpleNamespace(
                query_motion_control_state=query,
                switch_group=switch,
                velocity_cls=Se2VelocityCommandData,
                session=SimpleNamespace(declare_subscriber=subscribe),
            ),
            options_type=QueryOptions,
            check_alive=lambda: None,
        )

        @contextmanager
        def connector(session):
            self.assertEqual(session, self.root)
            yield self.ctrl

        stack.enter_context(patch.object(sdk, "open_controller", connector))
        stack.enter_context(patch.object(self.mod, "time", self.clock))

    def go(self):
        def health():
            if self.needs_health:
                raise ValueError("telemetry unavailable")

        return self.mod.enter_default_walk(self.root, health)

    def test_one_transition_and_no_speed_sender(self):
        r = self.go()
        self.assertEqual(r["status"], "switched")
        self.assertEqual(r["requested_policy"], "default")
        ((dest, policy, opts),) = self.calls
        self.assertEqual(
            (dest, policy, opts.expected_group, opts.force), ("locomotion", "default", "stand", False)
        )
        self.assertTrue(opts.command_id)
        self.assertGreaterEqual(self.now - 100, 0.5)
        self.assertGreaterEqual(len(self.query_times), 3)
        logs = [json.loads(l) for l in Path(r["log"]).read_text().splitlines()]
        self.assertEqual(sum(e["event"] == "send_attempt" for e in logs), 1)

    def test_already_walks_without_claiming_policy(self):
        self.group = self.target = "locomotion"
        r = self.go()
        self.assertEqual((r["status"], r["requested_policy"]), ("already_locomotion", None))
        self.assertFalse(self.calls)

    def test_busy_wrong_group_unhealthy_unknown_or_bad_raw_zero_blocks_request(self):
        for flag in ("busy", "bad_id", "no_echo", "brief", "needs_health", "sitting"):
            with self.subTest(flag=flag):
                if flag == "sitting":
                    self.group = self.target = "sit_down"
                else:
                    setattr(self, flag, True)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.go()
                self.assertFalse(self.calls)
                setattr(self, flag, False)

    def test_rejected_or_uncertain_never_resends(self):
        for flag in ("denied", "timeout", "bad_command_id", "never_settles", "drop_after"):
            with self.subTest(flag=flag):
                self.calls.clear()
                self.group = self.target = "stand"
                setattr(self, flag, True)
                with self.assertRaises(RuntimeError):
                    self.go()
                self.assertEqual(len(self.calls), 1)
                setattr(self, flag, False)


if __name__ == "__main__":
    unittest.main()
