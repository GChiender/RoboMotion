"""Offline contract for session ownership, action selection and local SSH forwarding."""

import fcntl
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parents[1]
ENTRY = HERE / "motion"


class SessionCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.session = self.root / "capture"
        self.session.mkdir()
        self.owner = (self.session / "record.lock").open("x")
        self.addCleanup(self.owner.close)
        fcntl.flock(self.owner, fcntl.LOCK_EX)
        self.meta(
            "session.json",
            dict(
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                host_mono_ns=time.monotonic_ns(),
            ),
        )
        self.meta("capture.json", dict(state="recording", ready=True))

    def meta(self, file, value):
        (self.session / file).write_text(json.dumps(value))

    def run_cli(self, *args):
        self.assertTrue(ENTRY.is_file(), "缺少现场入口 motion")
        return subprocess.run(
            ["/usr/bin/python3", "-B", str(ENTRY), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_action_pair_exclusive_and_append_only(self):
        for verb, label, ok in [
            ("end", "走廊", False),
            ("start", "行走", True),
            ("start", "转弯", False),
            ("end", "转弯", False),
            ("end", "行走", True),
            ("start", "行走", False),
        ]:
            with self.subTest(verb=verb, label=label):
                proc = self.run_cli("mark", self.session, verb, label)
                self.assertEqual(proc.returncode == 0, ok, proc.stderr)
        rows = [json.loads(s) for s in (self.session / "markers.jsonl").read_text().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["start", "end"])
        self.assertLess(rows[0]["host_mono_ns"], rows[1]["host_mono_ns"])

    def test_new_action_waits_for_ready_and_cannot_escape(self):
        self.assertNotEqual(self.run_cli("mark", self.session, "start", "../../wrong").returncode, 0)
        self.meta("capture.json", dict(state="recording", ready=False))
        self.assertNotEqual(self.run_cli("mark", self.session, "start", "转弯").returncode, 0)
        self.assertFalse((self.session / "markers.jsonl").exists())

    def test_record_does_not_reuse_existing_session(self):
        self.assertNotEqual(self.run_cli("record", self.session, "--seconds", "1").returncode, 0)
        self.assertFalse((self.session / "raw").exists())
