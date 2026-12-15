"""Construct only temporary wire records. No action runner or connection."""

import gzip
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_axis_response import axis_response

MS = 1_000_000
T = 200_000 * MS
HOST = 20_000 * MS
NAMES = [
    f"{leg}_{part}_joint"
    for leg in ("RR", "FR", "RL", "FL")
    for part in ("hip", "thigh", "calf", "foot")
]
IDS = b"".join(struct.pack("<I", len(x)) + x.encode() for x in NAMES)
MIT, STATE = "latentos/joint_command_mit", "latentos/joint_state"


def packet(topic, t, walk, fault):
    mit = topic == MIT
    header = struct.pack(
        "<4sBBHQbqb",
        b"LOCD",
        1,
        0,
        0,
        0xAAD60186E8DFB393 if mit else 0x04CE1C56C31CAD3A,
        1,
        T + t * MS,
        16,
    )
    beat = (t // 4 + (fault == "beat")) % 200
    if mit:
        leg = [0.2, 0, 0, 80, 9, 110 if walk else 150]
        wheel = [0, 1 if walk else 0, 0, 0, 3 if walk else 5, 60]
        body = [*sum(([leg] * 3 + [wheel] for _ in range(4)), [])]
        if fault == "unknown":
            body[15] = [*wheel[:-1], 59]
        tail = struct.pack("<96d16h", *(v for col in zip(*body) for v in col), *([beat] * 16))
    else:
        rate = (
            [0, 0, 0, -4, 0, 0, 0, 3, 0, 0, 0, -2, 0, 0, 0, 1]
            if t == 49
            else [0 if 0 <= t < 1200 else 9] * 16
        )
        if fault == "nan":
            rate[3] = float("nan")
        states = [4096] * 16
        errors = [0] * 16
        if fault == "bad_state":
            states[7] = 0
        if fault == "error_flag":
            errors[12] = 1
        tail = struct.pack("<48d80h", *([0] * 16 + rate + [0] * 48 + states + errors + [0] * 16))
    if fault == "fake":
        header = header[:4] + bytes(12) + header[16:]
    return (header + IDS + tail).hex()


class Response(unittest.TestCase):
    def observe(self, delay=49, fault=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw, se = (Path(tmp.name) / f for f in ("raw.gz", "arb.gz"))
        info = dict(
            action="下探前进",
            execution_status="finished",
            start_ns=HOST - 2000 * MS,
            end_ns=HOST + 3200 * MS,
            target=dict(x=0.21, y=0, yaw=0),
        )
        with gzip.open(se, "wt", compresslevel=1) as f:
            for t in range(-2000, 3200, 50):
                x = 0.21 if 0 <= t < 1200 else 0
                if t == 100 and fault == "reverse":
                    x = -0.21
                buf = struct.pack(
                    "<4sBBHQbqddd", b"LOCD", 1, 0, 0, 0xA5A0714C5AD2F368, 1, T + t * MS, x, 0, 0
                )
                f.write(
                    json.dumps(
                        dict(
                            topic="latentos/mc/se2_velocity_command",
                            send_time_ns=T + t * MS,
                            host_mono_ns=HOST + t * MS,
                            x=x,
                            y=0,
                            yaw=0,
                            wire_hex=buf.hex(),
                        )
                    )
                    + "\n"
                )
        with gzip.open(raw, "wt", compresslevel=1) as f:
            for t in range(-1999, 3200, 4):
                for topic in (MIT, STATE):
                    if t == 49 and fault == "gap" and topic == MIT:
                        continue
                    wire = packet(topic, t, delay <= t < 1200, fault if t == 49 else None)
                    f.write(json.dumps([T + t * MS, HOST + t * MS, topic, wire]) + "\n")
        result = axis_response(raw, se, info)
        json.dumps(result, allow_nan=False)
        self.assertFalse(result["physical_motion_verified"])
        return result

    def test_board_latency_named_peaks(self):
        x = self.observe()
        self.assertEqual(x["status"], "available", x)
        self.assertEqual(x["target_start_board_ns"], T)
        self.assertEqual(x["target_end_board_ns"], T + 1200 * MS)
        self.assertEqual(x["first_walk_board_ns"], T + 49 * MS)
        self.assertEqual(x["walk_delay_ms"], 49)
        self.assertEqual(x["tail_100ms"], "walk")
        self.assertEqual(x["wheel_peak_abs_rad_s"], dict(FL=1, RL=2, FR=3, RR=4))

    def test_no_marker_and_mixed(self):
        x = self.observe(1300)
        self.assertEqual(x["tail_100ms"], "stand")
        self.assertIsNone(x["walk_delay_ms"])
        self.assertEqual(self.observe(1153)["tail_100ms"], "mixed")

    def test_each_joint_feedback_flag(self):
        for fault in ("bad_state", "error_flag"):
            with self.subTest(fault=fault):
                x = self.observe(fault=fault)
                self.assertEqual(x["status"], "unavailable", x)
                self.assertIsNone(x["wheel_peak_abs_rad_s"])

    def test_unverified(self):
        for case in ("gap", "fake", "reverse", "unknown", "beat", "nan", "early"):
            with self.subTest(case=case):
                x = self.observe(-3 if case == "early" else 49, case)
                self.assertEqual(x["status"], "unavailable", x)
                self.assertTrue(x["issues"])
                self.assertIsNone(x["walk_delay_ms"])
        self.assertEqual(axis_response(None, None, None)["status"], "unavailable")
