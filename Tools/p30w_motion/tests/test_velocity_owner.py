"""End-to-end local arbitration cases. No hardware or external transport."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "motion"
Z = [0, 0, 0]
F = [.1, 0, 0]
R = [0, 0, -.25]


def tick(t, pad=None, sdk=None, **opts):
    frame = {"t_ms": t, "safe": True, **opts}
    if pad is not None:
        frame["gamepad"] = [t, pad]
    if sdk is not None:
        frame["sdk"] = [t, sdk]
    return frame


def run_cli(records):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "events.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return subprocess.run([str(CLI), "handover", "--replay", str(path)],
                              capture_output=True, text=True, timeout=4)


class DynamicOwner(unittest.TestCase):
    def replay(self, records):
        proc = run_cli(records)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(rows), len(records))
        return rows

    def test_takeover_requires_actual_input_and_release_invalidates_task(self):
        rows = self.replay([tick(0, Z, F), tick(20, Z, F), tick(40, R, F),
                            tick(60, Z, F), tick(80, Z, F), tick(100, Z, F, resume=True),
                            tick(120, Z, F)])
        self.assertEqual([r["owner"] for r in rows], ["sdk", "sdk", "gamepad"]+["sdk"]*4)
        self.assertEqual([r["velocity"] for r in rows], [F,F,R,Z,Z,Z,F])
        self.assertEqual([r["paused"] for r in rows], [False,False,True,True,True,False,False])

    def test_stick_axes_use_mapped_deadzone(self):
        def raw(t, x=128, y=-129, rx=128, hat=0):
            row = tick(t, sdk=F)
            row["axes"] = [t, {"0":x, "1":y, "3":rx, "4":0, "16":hat, "17":0}]
            return row
        rows = self.replay([raw(0, 200, -100), raw(20,y=-32768), raw(40,x=32767),
                            raw(60,rx=-32768),raw(80),raw(100,hat=1)])
        self.assertEqual([r["owner"] for r in rows],
                         ["sdk", "gamepad","gamepad","gamepad","sdk","hold"])
        self.assertEqual([r["velocity"] for r in rows], [F,[1,0,0],[0,-1,0],[0,0,1],Z,Z])

    def test_continue_sdk_only_with_no_manual_input(self):
        rows = self.replay([tick(k,Z,F) for k in range(0,2000,20)]+[tick(2000,[0,.001,0],F)])
        self.assertTrue(all(r["velocity"]==F and r["owner"]=="sdk" for r in rows[:-1]))
        self.assertEqual(rows[-1]["owner"],"gamepad")  # post-deadzone candidate

    def test_gamepad_silence_is_not_release(self):
        rows = self.replay([tick(0,R,F),tick(499,sdk=F),tick(500,sdk=F),
                            tick(501,Z,F,resume=True),tick(502,Z,F)])
        self.assertEqual([r["velocity"] for r in rows],[R,R,Z,Z,Z])
        self.assertEqual(rows[2]["owner"],"hold")
        self.assertTrue(rows[-1]["paused"])

    def test_expiry_is_checked_before_a_late_packet(self):
        for key in ("sdk","gamepad"):
            events=[tick(0,Z,F),tick(499,Z if key=="sdk" else None,F if key=="gamepad" else None),
                    tick(500,Z,F),tick(501,Z,F)]
            rows=self.replay(events)
            self.assertEqual([r["velocity"] for r in rows],[F,F,Z,Z])
            self.assertTrue(rows[-1]["paused"])

    def test_expired_or_delayed_sdk_never_restarts(self):
        events=[tick(0,Z,F),tick(499,Z),tick(500,Z),tick(520,Z,F),
                tick(540,Z,resume=True),tick(560,Z),tick(580,Z,F)]
        events[5]["sdk"]=[530,F]  # sent before resume, arrived after
        rows=self.replay(events)
        self.assertEqual([r["velocity"] for r in rows],[F,F,Z,Z,Z,Z,F])

    def test_unknown_at_start_requires_fresh_neutral(self):
        rows=self.replay([tick(0,sdk=F),tick(20,Z,F,resume=True),tick(40,Z,F)])
        self.assertEqual([r["velocity"] for r in rows],[Z,Z,Z])
        self.assertEqual(rows[0]["owner"],"hold")

    def test_inhibit_does_not_replay_manual_or_sdk(self):
        for block in ({"safe":False},{"override":"sbus"},{"override":"mavlink"}):
            rows=self.replay([tick(0,Z,F),tick(20,R,F,**block),tick(40,sdk=F),
                              tick(60,Z,F,resume=True),tick(80,Z,F)])
            self.assertEqual([r["velocity"] for r in rows],[F,Z,Z,Z,Z])
            self.assertEqual(rows[1]["owner"],"hold")

    def test_out_of_order_or_malformed_input_ends_replay(self):
        for bad in (tick(0,Z),tick(20,[0,None,0]),tick(20,Z,[True,0,0]),
                    tick(20,Z,[0,0,float("nan")]),tick(20,Z,safe=1),
                    {"t_ms":20,"safe":True,"sdk":[21,F]},
                    {"t_ms":20,"safe":True,"gamepad":[0,R]}):
            result=run_cli([tick(0,Z,F),bad,tick(50,Z,F)])
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(len(result.stdout.splitlines()),1)
            self.assertNotIn("Traceback",result.stderr)

    def test_held_resume_never_clears_a_later_pause(self):
        rows = self.replay([tick(t, R if t == 20 else Z, F, resume=t != 100)
                            for t in range(0, 161, 20)])
        self.assertEqual([r["velocity"] for r in rows], [F, R, Z, Z, Z, Z, Z, F, F])

    def test_held_resume_across_fault_is_not_authorization(self):
        rows = self.replay([tick(t, Z, F, safe=t != 20, resume=t >= 20)
                            for t in range(0, 121, 20)])
        self.assertEqual([r["velocity"] for r in rows], [F]+[Z]*6)
        self.assertTrue(rows[-1]["paused"])

    def test_session_error_ends_velocity_selection(self):
        from Tools.p30w_motion.velocity_owner import VelocityOwner
        arb = VelocityOwner()
        arb.step(**tick(0, Z, F))
        with self.assertRaises(ValueError):
            arb.step(**tick(20, [1,0,float("inf")], F))
        self.assertEqual(arb.step(**tick(40, Z, F)).owner, "hold")

    def test_resume_expires_while_waiting_for_first_sdk_frame(self):
        for gap, expected in [(499, F), (500, Z), (501, Z)]:
            with self.subTest(gap=gap):
                rows = self.replay([tick(0,R),tick(20,Z),tick(40,Z,resume=True),
                                    tick(300,Z),tick(40+gap,Z,F)])
                self.assertEqual(rows[-1]["velocity"], expected)

    def test_missing_health_proof_invalidates_session(self):
        from Tools.p30w_motion.velocity_owner import VelocityOwner
        arb = VelocityOwner()
        arb.step(**tick(0, Z, F))
        with self.assertRaises((TypeError, ValueError)):
            arb.step(20)
        self.assertEqual(arb.step(**tick(40, Z, F)).owner, "hold")
