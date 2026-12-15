"""Provenance checks with closed, local gzip shards and independent session identities."""

import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibration_sessions import check_split, inspect_session  # noqa: E402


class CaptureSources(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, name, chunks, compression=1, failed=False):
        p = self.root / name
        (p / "raw").mkdir(parents=True)
        events = p / "command_events"
        events.mkdir()
        (p / "capture.json").write_text(json.dumps(dict(state="completed", closed_segments=len(chunks))))
        (p / "session.json").write_text(
            json.dumps(dict(source_kind="synthetic", device="test", capture_id=name, urdf_sha256="9" * 64))
        )
        (events / "events.jsonl").write_text("")
        (events / "summary.json").write_text(
            json.dumps(
                dict(
                    event_count=0,
                    status="partial_failure" if failed else "no_changes",
                    session=str(p),
                    comparison_urdf_sha256="9" * 64,
                )
            )
        )
        for i, data in enumerate(chunks, 1):
            (p / "raw" / f"{i:06d}.jsonl.gz").write_bytes(
                gzip.compress(data, compresslevel=compression, mtime=compression)
            )
        return p

    def test_split_recompressed_and_resharded_raw_with_no_event_windows(self):
        a = b'[1000,100,"latentos/imu","01"]\n'
        b = b'[1001,101,"latentos/imu","02"]\n'
        one = inspect_session(self.source("first", [a, b]))
        self.assertIn(hashlib.sha256(a).hexdigest(), one.info["raw_hashes"])
        self.assertEqual(one.info.get("host_mono_range"), [100, 101])
        for chunks in ([b], [a + b]):
            other = inspect_session(self.source("second" + str(len(chunks[0])), chunks, 9))
            with self.assertRaisesRegex(ValueError, "副本|重复"):
                check_split([one.info], [other.info])

    def test_open_corrupt_or_missing_shard_cannot_enter_split(self):
        p = self.source("a", [b'[1000,100,"imu","01"]\n'])
        lock = p / "capture-writer.lock"
        with lock.open("w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "采集"):
                inspect_session(p)
        shard = p / "raw/000001.jsonl.gz"
        shard.write_bytes(shard.read_bytes()[:-4])
        with self.assertRaises((ValueError, EOFError, OSError)):
            inspect_session(p)
        shard.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            inspect_session(p)

    def test_partial_no_event_remains_explicit(self):
        p = self.source("partial", [b'[1000,100,"imu","01"]\n'], failed=True)
        (row,) = inspect_session(p).windows()
        self.assertEqual(row["reason"], "partial_failure")
        self.assertIsNone(row["window"])

    def test_zero_packet_closure_requires_consistent_capture_counts(self):
        import shutil

        p = self.source("empty", [])
        shutil.rmtree(p / "command_events")
        capture = p / "capture.json"
        status = dict(
            state="incomplete", closed_segments=0, frames={"latentos/imu": 0, "latentos/joint_state": 0}
        )
        capture.write_text(json.dumps(status))
        try:
            source = inspect_session(p)
        except FileNotFoundError:
            source = None
        self.assertIsNotNone(source, "a truly empty closed capture needs an explicit no_packets report")
        (row,) = source.windows()
        self.assertIsNone(row["window"])
        self.assertEqual(row["reason"], "no_packets")
        for state, frames in [("recording", {"latentos/imu": 0}), ("incomplete", {"latentos/imu": 1})]:
            capture.write_text(json.dumps(dict(status, state=state, frames=frames)))
            with self.assertRaises((ValueError, FileNotFoundError)):
                inspect_session(p)
        capture.write_text(json.dumps(status))
        (p / "raw/000001.jsonl.gz.partial").write_bytes(b"incomplete")
        with self.assertRaises((ValueError, FileNotFoundError)):
            inspect_session(p)

    def test_cropped_capture_without_events_is_rejected_on_shared_host_clock(self):
        a = self.source("a", [b'[2000,100,"imu","01"]\n[2100,200,"imu","02"]\n'])
        b = self.source("b", [b'[2030,130,"imu","01"]\n[2090,190,"imu","04"]\n'])
        for p in (a, b):
            meta = json.loads((p / "session.json").read_text())
            (p / "session.json").write_text(json.dumps(dict(meta, boot_id="verified-same-host-boot")))
        with self.assertRaisesRegex(ValueError, "时间重叠"):
            check_split([inspect_session(a).info], [inspect_session(b).info])
