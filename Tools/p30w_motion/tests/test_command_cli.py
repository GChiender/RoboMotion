"""Exercise the operator command on actual P30W wire messages with a known response."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from prepare import NAMES, STATE, TARGET, TOPICS, TYPES  # noqa: E402

NS = 1_000_000
EPOCH = 1_796_000_000_000_000_000
ENTRY = HERE / "motion"
ACTUATED = "FL_foot_joint"


def wire(kind, ms, changing=True):
    topic = next(topic for topic, key in TOPICS.items() if key == kind)
    stamp = EPOCH + ms * NS
    msg = TYPES[topic]()
    msg.schema_version = 1
    msg.send_time_ns = stamp
    if kind == "imu":
        for sub in (msg.angular_velocity, msg.acceleration, msg.quaternion):
            sub.schema_version, sub.send_time_ns = 1, stamp
        msg.acceleration.z = 9.81
        msg.angular_velocity.z = (ms % 13 - 6) * 0.0001
        msg.quaternion.w = 1.0
    elif kind in ("state", "target"):
        msg.joint_num, msg.joint_name = 16, list(NAMES)
        for field in STATE if kind == "state" else TARGET:
            data = []
            for name in NAMES:
                if kind == "target":
                    value = {"damping": 2, "max_effort": 60, "heart": (ms // 2) % 200}.get(field, 0)
                    if changing and field == "velocity" and name == ACTUATED and ms >= 400:
                        value = 0.5
                else:
                    value = {"state_num": 4096, "motor_temp": 30, "pcb_temp": 30}.get(field, 0)
                    if field == "position":
                        value = 2.9 if "thigh" in name else -2.5 if "calf" in name else 0
                        if changing and name == ACTUATED and ms >= 424:
                            value = (ms - 424) * 0.0005
                    if changing and field == "velocity" and name == ACTUATED and ms >= 424:
                        value = 0.5
                data.append(value)
            setattr(msg, field, data)
    return [stamp + 9_000_000, 9_000_000_000 + ms * NS, topic, msg.encode().hex()]


def raw_fixture(session, changing=True, outage=None):
    (session / "raw").mkdir(parents=True)
    counts = {}
    for segment in range(2):
        with gzip.open(session / "raw" / f"{segment + 1:06d}.jsonl.gz", "wt") as stream:
            for ms in range(segment * 400, (segment + 1) * 400):
                if outage and outage[0] <= ms < outage[1]:
                    continue
                for kind in ("target", "imu", "state", "cmd"):
                    if ms % {"target": 2, "state": 2, "imu": 5, "cmd": 20}[kind]:
                        continue
                    row = wire(kind, ms, changing)
                    stream.write(json.dumps(row) + "\n")
                    counts[row[2]] = counts.get(row[2], 0) + 1
    (session / "capture.json").write_text(
        json.dumps(dict(state="complete", closed_segments=2, frames=counts))
    )


class AutoCLI(unittest.TestCase):
    def invoke(self, *args, env=None):
        return subprocess.run(
            [str(ENTRY), *map(str, args)], capture_output=True, text=True, timeout=90, env=env
        )

    def test_parser_and_window_validation(self):
        self.assertIn("--command-events", self.invoke("compare", "--help").stdout)
        self.assertIn("--pre-ms", self.invoke("record", "--help").stdout)
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "new"
            p = self.invoke("record", session, "--pre-ms", "-2", "--endpoint", "127.0.0.1:1")
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(session.exists())

    def test_no_event_from_heartbeat_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "test"
            raw_fixture(session, changing=False)
            model = Path(tmp) / "unused.urdf"
            model.write_text('<robot name="no_changed_commands"/>')
            first = self.invoke("compare", session, "--command-events", "--urdf", model)
            self.assertEqual(first.returncode, 0, first.stderr)
            summary = json.loads((session / "command_events" / "summary.json").read_text())
            self.assertEqual(summary["event_count"], 0)
            self.assertEqual(summary["status"], "no_changes")
            self.assertTrue((session / "command_events" / "gaps.jsonl").is_file())
            duplicate = self.invoke("compare", session, "--command-events", "--urdf", model)
            self.assertNotEqual(duplicate.returncode, 0)

    def test_missing_mit_is_not_evidence_of_a_constant_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp) / "session"
            (s / "raw").mkdir(parents=True)
            with gzip.open(s / "raw/000001.jsonl.gz", "wt") as source:
                for ms in (2, 4, 6):
                    source.write(json.dumps(wire("state", ms)) + "\n")
            model = Path(tmp) / "p.urdf"
            model.write_text('<robot name="unused"/>')
            p = self.invoke("compare", s, "--command-events", "--urdf", model)
            self.assertEqual(p.returncode, 2, p.stderr)
            report = json.loads((s / "command_events/summary.json").read_text())
            self.assertEqual(report["status"], "no_comparable_commands")
            self.assertEqual(report["comparable_target_pairs"], 0)

    def test_independent_measurement_survives_unavailable_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Path(tmp) / "session"
            raw_fixture(s)
            model = Path(tmp) / "p.urdf"
            model.write_text('<robot name="unavailable"/>')
            p = self.invoke(
                "compare",
                s,
                "--command-events",
                "--urdf",
                model,
                "--pre-ms",
                "200",
                "--post-ms",
                "180",
                env={**os.environ, "P30_SIM_PYTHON": str(s / "missing-python")},
            )
            self.assertEqual(p.returncode, 2, p.stderr)
            out = s / "command_events"
            self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "partial_failure")
            row = json.loads((out / "events/000001/response.json").read_text())["joints"][0]
            self.assertEqual(row["joint"], ACTUATED)
            self.assertEqual(row["real"]["interval_ms"], [22.0, 24.0])


if __name__ == "__main__":
    unittest.main()
