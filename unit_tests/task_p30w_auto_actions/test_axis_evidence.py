"""Synthetic log fixtures only. No hardware, SDK clients or motion simulation."""

import gzip
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_axis_evidence import axis_evidence

STEP = 100_000_000
START = 100 * STEP
ZERO = (0.0, 0.0, 0.0)
TARGETS = {
    "纯左横移": (0.0, 0.60, 0.0),
    "纯右横移": (0.0, -0.60, 0.0),
    "纯前进": (0.24, 0.0, 0.0),
    "纯后退": (-0.34, 0.0, 0.0),
}


def velocity(values):
    return dict(zip(("x", "y", "yaw"), values))


def wire(r):
    return struct.pack(
        "<4sBBHQbqddd",
        b"LOCD",
        1,
        0,
        0,
        0xA5A0714C5AD2F368,
        1,
        r["send_time_ns"],
        r["x"],
        r["y"],
        r["yaw"],
    ).hex()


class AxisEvidence(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.journal = Path(work.name) / "commands.jsonl"
        self.readback = Path(work.name) / "arbitrated_se2.jsonl.gz"
        self.fixture()

    def fixture(self, action="纯左横移", lag=40_000_000, vector=None):
        v = TARGETS[action] if vector is None else vector
        n = {"短时左横移":6, "下探左横移2秒":20}.get(action,12)
        self.info = dict(
            action=action,
            execution_status="finished",
            start_ns=START - 3 * STEP,
            end_ns=START + (44 + n) * STEP,
            target=velocity(v),
            schedule=dict(pre_s=2, move_s=n / 10, post_s=2, rate_hz=10),
            result=dict(
                start_mono_ns=START,
                end_mono_ns=START + (40 + n) * STEP,
                action=action,
                send_count=40 + n,
                arbiter_zero_observed=True,
                physical_stop_verified=False,
            ),
        )
        self.events = []
        for i in range(40 + n):
            phase = "pre" if i < 20 else ("move" if i < 20 + n else "post")
            for event in ("send_attempt", "sent"):
                self.events.append(
                    dict(
                        event=event,
                        seq=i + 1,
                        host_mono_ns=START + i * STEP,
                        phase=phase,
                        **velocity(v if phase == "move" else ZERO),
                    )
                )
        self.data = []
        for t in range(self.info["start_ns"], self.info["end_ns"], 20_000_000):
            move = START + 20 * STEP + lag <= t < START + (20 + n) * STEP + lag
            self.data.append(
                dict(
                    host_mono_ns=t,
                    send_time_ns=t + 222_000_000_000,
                    **velocity(v if move else ZERO),
                    topic="latentos/mc/se2_velocity_command",
                )
            )

    def evaluate(self):
        with self.journal.open("w") as f:
            for x in self.events:
                f.write(json.dumps(x) + "\n")
        with gzip.open(self.readback, "wt") as f:
            for x in self.data:
                r = dict(x)
                if all(k in r for k in ("send_time_ns", "x", "y", "yaw")) and "wire_hex" not in r:
                    r["wire_hex"] = wire(r)
                f.write(json.dumps(r) + "\n")
        result = axis_evidence(self.readback, self.journal, self.info)
        json.dumps(result, allow_nan=False)
        return result

    def test_ax1_each_direction(self):
        for name, v in TARGETS.items():
            with self.subTest(name=name):
                self.fixture(name)
                x = self.evaluate()
                self.assertEqual(x["issues"], [])
                self.assertEqual(x["max_abs"], velocity(map(abs, v)))
                self.assertEqual(x["samples"], 295)
                self.assertEqual(x["matched"], 60)
                self.assertEqual(x["cross_axis_count"], 0)
                self.assertIsNone(x["first_cross_axis_board_ns"])
                self.assertTrue(x["final_zero_observed"])
                self.assertIs(x["physical_stop_verified"], False)

    def test_ax2_invalid_metadata(self):
        for key, value in (
            ("action", "后退"),
            ("execution_status", "aborted"),
            ("end_ns", None),
            ("target", velocity((0.0, -0.6, 0.0))),
            ("result", {}),
            ("target", dict(x=0, y=0.6, yaw=0, other=1)),
        ):
            self.fixture()
            self.info[key] = value
            self.assertTrue(self.evaluate()["issues"], key)
        for key, value in (("move_s", 1.0), ("pre_s", 1), ("extra", False), ("rate_hz", True)):
            self.fixture()
            self.info["schedule"][key] = value
            self.assertTrue(self.evaluate()["issues"], key)
        for key, value in (
            ("end_mono_ns", START + 51 * STEP),
            ("send_count", True),
            ("arbiter_zero_observed", False),
        ):
            self.fixture()
            self.info["result"][key] = value
            self.assertTrue(self.evaluate()["issues"], key)

    def test_ax2_order_target_or_count(self):
        for kind in (
            "removed",
            "extra",
            "duplicate",
            "phase",
            "velocity",
            "cross",
            "error",
            "early",
            "late",
            "burst",
            "axis_conflict",
            "unpaired",
            "before",
        ):
            with self.subTest(kind=kind):
                self.fixture()
                if kind == "removed":
                    del self.events[48:50]
                if kind == "extra":
                    self.events.extend(self.events[-2:])
                if kind == "duplicate":
                    self.events[20]["seq"] = 10
                if kind == "phase":
                    self.events[10]["phase"] = "move"
                if kind == "velocity":
                    self.events[43]["y"] = -0.60
                if kind == "cross":
                    self.events[40]["x"] = 0.01
                if kind == "error":
                    self.events[63]["event"] = "send_error"
                if kind == "early":
                    self.events[42]["host_mono_ns"] -= 1
                if kind == "late":
                    for row in self.events[42:44]:
                        row["host_mono_ns"] += 50_000_001
                if kind == "burst":
                    for row in self.events[42:44]:
                        row["host_mono_ns"] += 25_000_001
                if kind == "axis_conflict":
                    self.events.append(dict(event="axis_conflict"))
                if kind == "unpaired":
                    self.events.pop(-2)
                if kind == "before":
                    self.events[42]["host_mono_ns"] += 1
                self.assertTrue(self.evaluate()["issues"], kind)

    def test_ax2_within_deadline_and_delayed_connection(self):
        for i in (42, 43):
            self.events[i]["host_mono_ns"] += 25_000_000
        self.assertEqual(self.evaluate()["issues"], [])

    def test_ax3_full_window_crosses(self):
        for i, k in ((0, "x"), (40, "yaw"), (120, "x"), (-1, "yaw")):
            self.data[i][k] = -0.001
        x = self.evaluate()
        self.assertIn("axis_cross_on_readback", x["issues"])
        self.assertEqual(x["cross_axis_count"], 4)
        self.assertEqual(x["first_cross_axis_board_ns"], self.data[0]["send_time_ns"])
        self.assertFalse(x["final_zero_observed"])
        self.assertEqual(x["max_abs"], {"x": 0.001, "y": 0.6, "yaw": 0.001})

    def test_ax3_target_contiguity(self):
        for i, y in [
            (0, 0.60),
            (100, 0.60),
            (122, -0.60),
            (120, 0.40),
            (120, 0.0),
            (178, 0.60),
            (-1, 0.60),
        ]:
            with self.subTest(index=i, value=y):
                self.fixture()
                self.data[i]["y"] = y
                self.assertTrue(self.evaluate()["issues"])
        self.fixture()
        for row in self.data:
            row["y"] = 0.0
        self.assertTrue(self.evaluate()["issues"])
        self.fixture()
        for row in self.data[130:]:
            row["y"] = 0.60
        x = self.evaluate()
        self.assertTrue(x["issues"])
        self.assertFalse(x["final_zero_observed"])

    def test_ax3_boundaries(self):
        for lag in (0, 280_000_000):
            self.fixture("纯后退", lag)
            self.data[120]["yaw"] = 1.0e-5
            self.assertEqual(self.evaluate()["issues"], [])
        self.fixture(lag=300_000_000)
        self.assertIn("axis_target_echo_late", self.evaluate()["issues"])
        self.fixture()
        for r in self.data:
            if START + 32 * STEP <= r["host_mono_ns"] < START + 35 * STEP:
                r["y"] = 0.6
        self.assertIn("axis_stop_echo_late", self.evaluate()["issues"])

    def test_ax4_invalid_readback(self):
        for key, value in [
            ("x", float("nan")),
            ("x", True),
            ("x", float("inf")),
            ("decode_error", "bad"),
            ("send_time_ns", 0),
            ("topic", "latentos/imu"),
            ("wire_hex", "bad"),
        ]:
            with self.subTest(field=key, value=value):
                self.fixture()
                self.data[80][key] = value
                self.assertTrue(self.evaluate()["issues"])
        for bounds in [(0, 7), (75, 90), (280, 295), (0, 295)]:
            self.fixture()
            del self.data[slice(*bounds)]
            self.assertTrue(self.evaluate()["issues"])
        for key in ("host_mono_ns", "send_time_ns"):
            self.fixture()
            self.data[12][key] = self.data[10][key]
            self.assertTrue(self.evaluate()["issues"])

    def test_ax4_corrupt_files_never_abort(self):
        for state in ("missing", "torn", "bad", "truncated"):
            with self.subTest(state=state):
                self.evaluate()
                if state == "missing":
                    self.readback.unlink()
                if state == "torn":
                    with self.journal.open("ab") as f:
                        f.write(b"{")
                if state == "bad":
                    self.readback.write_bytes(b"not gzip")
                if state == "truncated":
                    self.readback.write_bytes(self.readback.read_bytes()[:-4])
                x = axis_evidence(self.readback, self.journal, self.info)
                self.assertTrue(x["issues"])
                json.dumps(x, allow_nan=False)

    def test_ax5_all_plan_levels(self):
        from auto_action_drive import AXIS_ACTIONS

        for action, v in AXIS_ACTIONS.items():
            with self.subTest(action=action):
                self.fixture(action, vector=v)
                self.assertEqual(self.evaluate()["issues"], [])
                bad = tuple(value * 1.1 for value in v)
                self.data[135].update(velocity(bad))
                self.assertTrue(self.evaluate()["issues"])

    def test_ax5_preserve_local_receiver_conflict(self):
        self.events.insert(44, dict(event="arbiter_sample", phase="move", x=0.02, y=0.60, yaw=0.0))
        r = self.evaluate()
        self.assertEqual(r["cross_axis_count"], 0)
        self.assertIn("axis_arbiter_conflict", r["issues"])

    def test_ax5_wire_matches_decoded(self):
        sample = self.data[0]
        sample["wire_hex"] = wire(dict(sample, x=0.12))
        self.assertIn("invalid_axis_se2", self.evaluate()["issues"])

    def test_short_left_distinguishes_local_from_parent_and_sdk(self):
        self.fixture("短时左横移", vector=(0.,.52,0.))
        self.events.insert(0, dict(event="axis_conflict", x=.07, y=.52, yaw=0.))
        self.events[2]["x"] = -.1
        self.data[0]["x"] = .2
        self.data[150]["x"] = -.2
        self.data[-1]["yaw"] = -.1
        result = self.evaluate()
        self.assertTrue(result["issues"])
        x = result["longitudinal_x"]
        self.assertEqual(x["sent"],dict(samples=46, forward=0,reverse=1))
        self.assertEqual(x["observer"],dict(samples=1, forward=1,reverse=0))
        self.assertEqual(x["readback"],dict(samples=265, forward=1,reverse=1))
        self.assertEqual(result["cross_axis_count"],3)
