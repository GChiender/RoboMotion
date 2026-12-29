"""Public local velocity monitor and replay tests. No physical channels."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

CLI = Path(__file__).resolve().parents[1] / "motion"
Z, F, R = [0, 0, 0], [.1, 0, 0], [0, 0, -.25]


def frame(t, **changes):
    return dict({"t_ms": t, "safe": True, "gamepad": [t, Z], "sdk": [t, F]}, **changes)


def start():
    return [frame(0, contact_ms=0), frame(20, resume=True, stopped=True),
            frame(40, contact_ms=40)]


class LinkStopTests(unittest.TestCase):
    def run_trace(self, events, *, invalid=False):
        with tempfile.NamedTemporaryFile("w") as stream:
            for event in events:
                print(json.dumps(event), file=stream)
            stream.flush()
            proc = subprocess.run([CLI, "link-stop", "--replay", stream.name],
                                  capture_output=True, text=True, timeout=5)
        self.assertEqual(proc.returncode == 0, not invalid, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def test_no_supervision_or_restart_stays_zero(self):
        rows = self.run_trace([frame(0), frame(20), frame(40, contact_ms=40), frame(60)])
        self.assertTrue(all(r["velocity"] == Z and r["paused"] for r in rows))
        self.assertEqual(rows[0]["reason"], "link_unconfirmed")
        self.assertEqual([r["velocity"] for r in self.run_trace(start())], [Z, Z, F])

    def test_explicit_loss_despite_local_traffic(self):
        rows = self.run_trace(start() + [frame(60, disconnected=True), frame(80),
                                          frame(100, contact_ms=59), frame(120, contact_ms=120),
                                          frame(140), frame(160), frame(180)])
        self.assertEqual(rows[3]["reason"], "link_lost")
        self.assertTrue(all(r["velocity"] == Z and r["paused"] for r in rows[3:]))

    def test_feedback_silence_boundary_and_delayed_refresh(self):
        rows = self.run_trace(start() + [frame(300), frame(539), frame(540), frame(560, contact_ms=560)])
        self.assertEqual([r["velocity"] for r in rows[-4:]], [F, F, Z, Z])
        self.assertEqual(rows[5]["reason"], "link_timeout")

    def test_scheduler_gap_must_survive_matching_fresh_packet(self):
        rows = self.run_trace(start() + [frame(540, contact_ms=540),
                                          frame(560, contact_ms=560), frame(580)])
        self.assertEqual(rows[3]["reason"], "link_timeout")
        self.assertTrue(all(r["paused"] and r["velocity"] == Z for r in rows[3:]))

    def test_old_feedback_cannot_hide_loss(self):
        rows = self.run_trace(start() + [frame(300, contact_ms=50), frame(549),
                                          frame(550, contact_ms=60), frame(570, contact_ms=70)])
        self.assertEqual([r["velocity"] for r in rows[-3:]], [F, Z, Z])

    def test_rearm_needs_stop_proof_new_edge_and_post_resume_command(self):
        rows = self.run_trace(start() + [
            frame(60, disconnected=True), frame(80, contact_ms=80, resume=True, stopped=True),
            frame(100, resume=True, stopped=True), frame(120), frame(140, resume=True),
            frame(160, resume=True, stopped=True), frame(180),
            frame(200, resume=True, stopped=True), frame(220, sdk=[201, F])])
        self.assertEqual([r["velocity"] for r in rows[3:]], [Z] * 8 + [F])
        self.assertEqual(rows[-2]["reason"], "await_new_sdk")

    def test_guard_respects_inhibits_and_manual_authority(self):
        for inhibit in ({"safe": False}, {"override": "sbus"}, {"override": "mavlink"}):
            rows = self.run_trace(start() + [frame(60, gamepad=[60, R]), frame(80, **inhibit),
                                              frame(100, gamepad=[100, R]), frame(120), frame(140)])
            self.assertEqual([r["velocity"] for r in rows[3:]], [R, Z, Z, Z, Z])

    def test_command_and_pad_streams_expire_independently(self):
        for key in ("sdk", "gamepad"):
            rows = self.run_trace(start() + [frame(t, contact_ms=t, **{key: None})
                                             for t in (200, 400, 539, 540)] + [frame(560)])
            self.assertEqual([r["velocity"] for r in rows[-3:]], [F, Z, Z])

    def test_malformed_or_replayed_proof_aborts(self):
        for change in ({"contact_ms": 61}, {"contact_ms": 40}, {"contact_ms": False},
                       {"stopped": 1}, {"disconnected": 0}):
            self.assertEqual(len(self.run_trace(start()+[frame(60, **change)], invalid=True)), 3)

    def test_ongoing_outage_does_not_move_recovery_deadline(self):
        rows = self.run_trace(start() + [
            frame(540), frame(600), frame(620, contact_ms=580),
            frame(640, stopped=True, resume=True), frame(660)])
        self.assertEqual([r["velocity"] for r in rows[-5:]], [Z, Z, Z, Z, F])

    def test_silent_sender_on_local_clock_latches_before_recovery(self):
        proc = subprocess.run([CLI, "link-stop", "--check-silence"], timeout=6,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["nonzero_before_loss"])
        self.assertEqual(report["loss_reason"], "link_timeout")
        self.assertGreaterEqual(report["expiry_elapsed_ms"], 500)
        self.assertEqual(report["reconnected_velocity"], Z)
        self.assertIsNone(report["physical_stop"])

    def test_after_disconnect_neither_stick_nor_sdk_bypasses_rearm(self):
        events = start()+[frame(60, disconnected=True), frame(80, contact_ms=80)]
        rows = self.run_trace(events+[frame(100, gamepad=[100, R]), frame(120)])
        self.assertEqual([r["velocity"] for r in rows[3:]], [Z]*4)
        for stamp, expected in ((81, Z), (100, Z), (101, R)):
            rows = self.run_trace(events + [
                frame(100, resume=True, stopped=True, gamepad=None, sdk=None),
                frame(120, gamepad=[stamp, R])])
            self.assertEqual(rows[-1]["velocity"], expected)

    def test_self_check_reports_stalled_clock(self):
        from Tools.p30w_motion import velocity_owner as v
        with patch.object(v, "local_cycles", return_value=iter([
                (t, v.Decision("sdk", F, False, "sdk_input")) for t in (0, 20, 40)
        ]+[(t, v.Decision("hold", Z, True, "link_timeout")) for t in (1540, 1560, 1580)])):
            with self.assertRaisesRegex(RuntimeError, "未按时锁停"):
                v.check_silence()
