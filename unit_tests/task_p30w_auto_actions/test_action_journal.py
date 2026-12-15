"""Exercise live command logging through run_trial with only a virtual plant."""
import contextlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from test_drive import Clock, ZERO
import test_runner
from test_turn_control import TurnPlant
import auto_action_turn


class ActionJournal(unittest.TestCase):
    def setUp(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.app, self.scene = fixture.mod, fixture.s
        self.clock = Clock()
        self.plant = TurnPlant(self.clock)
        self.plant.check_locomotion = lambda: None

    def run_plant(self, execute=None):
        return self.app.run_trial(
            self.scene, "原地左转5度",
            lambda *a, **kw: contextlib.nullcontext(self.plant),
            execute or (lambda *a: auto_action_turn.execute_turn(*a, clock=self.clock)),
        )

    def test_journal_sync_stall_never_counts_against_move_send_deadline(self):
        start = self.clock.t
        syncs = []
        real_fsync = os.fsync

        def fsync(fd):
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if path.name == "commands.jsonl":
                rows = path.read_text().splitlines()
                last = json.loads(rows[-1])
                if last["event"] == "arbiter_sample" and self.clock.t - start >= 2_300_000_000:
                    self.clock.t += 47_750_000
                else:
                    self.clock.t += 1_500_000
                syncs.append(last["event"])
            return real_fsync(fd)

        with patch.object(os, "fsync", fsync):
            try:
                trial = self.run_plant()
            except RuntimeError as exc:
                self.fail(f"日志持久化阻塞使模拟转向中止: {exc}")
        self.assertEqual(syncs, ["turn_complete"])
        self.assertEqual(json.loads((trial / "trial.json").read_text())["execution_status"], "finished")

    def test_process_exit_before_seal_leaves_complete_rows_visible_for_recovery(self):
        pid = os.fork()
        if pid == 0:
            try:
                def exit_early(action, plant, check, journal):
                    import time
                    journal(dict(event="send_attempt", seq=1, host_mono_ns=time.monotonic_ns(), host_unix_ns=time.time_ns()))
                    journal(dict(event="sent", phase="pre", seq=1, host_mono_ns=time.monotonic_ns(), host_unix_ns=time.time_ns()))
                    os._exit(17)
                self.run_plant(exit_early)
            finally:
                os._exit(18)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 17)
        trial, = (self.scene / self.app.OUTPUT).iterdir()
        rows = [json.loads(line) for line in (trial/"commands.jsonl").read_text().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["send_attempt", "sent"])
        self.app.prepare_export(self.scene, trial)
        meta = json.loads((trial / "trial.json").read_text())
        self.assertEqual(meta["execution_status"], "interrupted")
        self.assertEqual(meta["end_ns"], rows[-1]["host_mono_ns"]+1)

    def test_short_write_after_sending_motion_stops_and_preserves_complete_prefix(self):
        real_write = os.write
        injected = False

        def short_write(fd, wire):
            nonlocal injected
            if (not injected and os.readlink(f"/proc/self/fd/{fd}").endswith("/commands.jsonl")
                    and self.plant.target != ZERO):
                injected = True
                return real_write(fd, wire[:3])
            return real_write(fd, wire)

        with patch.object(os, "write", short_write), self.assertRaises(OSError):
            self.run_plant()
        self.assertTrue(injected)
        self.assertTrue(any(target != ZERO for _, target in self.plant.commands))
        self.assertEqual([target for _,target in self.plant.commands[-6:]], [ZERO]*6)
        trial, = (self.scene / self.app.OUTPUT).iterdir()
        lines = (trial/"commands.jsonl").read_bytes().splitlines(keepends=True)
        self.assertTrue(all(json.loads(line) for line in lines[:-1]))
        self.assertEqual(len(lines[-1]), 3)
        self.assertEqual(json.loads((trial/"trial.json").read_text())["execution_status"], "aborted")

    def test_deferred_disk_failure_at_seal_rejects_trial_after_zero(self):
        real_fsync = os.fsync

        def fsync(fd):
            if os.readlink(f"/proc/self/fd/{fd}").endswith("/commands.jsonl"):
                raise OSError("injected delayed-write failure")
            return real_fsync(fd)

        with patch.object(os, "fsync", fsync), self.assertRaises(OSError):
            self.run_plant()
        self.assertTrue(any(target != ZERO for _,target in self.plant.commands))
        self.assertEqual(self.plant.commands[-1][1], ZERO)
        trial, = (self.scene / self.app.OUTPUT).iterdir()
        self.assertEqual(json.loads((trial/"trial.json").read_text())["execution_status"], "aborted")
