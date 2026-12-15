import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "session"
        self.folder.mkdir()
        (self.folder / "session.json").write_text("{}")
        self.current = 1_000_000_000

    def clock(self):
        return self.current + 10_000_000_000, self.current

    def prepare(self):
        self.rec = capture.Recording(self.folder, 0.02, 0.1, clock=self.clock)
        self.addCleanup(self.rec.abandon)
        self.rec.transport(True, "connected", *self.clock())

    def packet(self, topic, body=b"\x01\x00\xff"):
        self.rec.sample(*self.clock(), topic, body)

    def records(self):
        return [json.loads(v) for v in (self.folder / "events.jsonl").read_text().splitlines()]

    def test_sync_rows_optional_missing_and_no_overwrite(self):
        self.prepare()
        for topic in capture.REQUIRED:
            self.packet(topic)
        self.assertTrue(json.loads((self.folder / "capture.json").read_text())["ready"])
        self.current += 20_000_000
        self.packet(capture.REQUIRED[0])
        self.assertEqual(self.rec.finish("operator", *self.clock()), 0)
        summary = json.loads((self.folder / "capture.json").read_text())
        self.assertEqual(summary["state"], "completed")
        self.assertFalse(summary["ready"])
        self.assertEqual(summary["missing_topics"], [capture.SE2])
        paths = sorted((self.folder / "raw").glob("*.jsonl.gz"))
        self.assertEqual(len(paths), 2)
        rows = []
        for p in paths:
            with gzip.open(p, "rt") as stream:
                rows.extend(map(json.loads, stream))
        self.assertEqual(rows[0], [11_000_000_000, 1_000_000_000, capture.REQUIRED[0], "0100ff"])
        self.assertEqual(len(rows), 4)
        with self.assertRaises(FileExistsError):
            capture.Recording(self.folder, 2, 0.1)

    def test_silence_recovers_then_transport_never_returns(self):
        self.prepare()
        for topic in capture.REQUIRED:
            self.packet(topic)
        self.current += 160_000_000
        self.rec.check(*self.clock())
        for topic in capture.REQUIRED:
            self.packet(topic)
        self.rec.transport(False, "disconnected", *self.clock())
        self.current += 120_000_000
        self.assertEqual(self.rec.finish("time_limit", *self.clock()), 2)
        records = self.records()
        self.assertEqual(sum(r["event"] == "topic_resumed" for r in records), 3)
        incomplete = records[-1]
        self.assertEqual(incomplete["state"], "incomplete")
        self.assertEqual(sum(r["event"] == "transport_down" for r in records), 1)
        self.assertTrue(all(isinstance(r["host_mono_ns"], int) for r in records))

    def test_queue_drop_intervals_and_bad_endpoint(self):
        ingress = capture.Ingress(1)
        t = capture.REQUIRED[0]
        ingress.accept(t, b"x")
        ingress.accept(t, b"y")
        ingress.accept(t, b"z")
        kind, fields = ingress.get(0)
        self.assertEqual(kind, "sample")
        ingress.finish()
        kind, fields = ingress.get(0)
        self.assertEqual(kind, "queue_loss")
        self.assertEqual(fields["count"], 2)
        self.assertLessEqual(fields["first_mono_ns"], fields["last_mono_ns"])
        for value in ["192.0.2.1:1", "127.0.0.1:65536", "localhost:0", "tcp/127.0.0.1:7447"]:
            with self.assertRaises(ValueError):
                capture.local_endpoint(value)
        self.assertEqual(capture.local_endpoint("[::1]:12345"), "[::1]:12345")

    def test_missing_required_and_initial_connection_failure(self):
        self.rec = capture.Recording(self.folder, 1, 0.1, clock=self.clock)
        self.addCleanup(self.rec.abandon)
        self.rec.transport(False, "connection_failed", *self.clock())
        self.current += 250_000_000
        self.assertEqual(self.rec.finish("time_limit", *self.clock()), 2)
        self.assertFalse(list((self.folder / "raw").glob("*.jsonl.gz")))
        status = json.loads((self.folder / "capture.json").read_text())
        self.assertEqual(set(status["missing_topics"]), set(capture.TOPICS))
        self.assertFalse(status["ready"])

    def test_known_queue_loss_marks_incomplete(self):
        self.prepare()
        for topic in capture.REQUIRED:
            self.packet(topic)
        self.rec.process(
            "queue_loss",
            dict(
                host_unix_ns=self.clock()[0],
                host_mono_ns=self.current,
                topic=capture.REQUIRED[1],
                count=2,
                first_mono_ns=self.current - 40,
                last_mono_ns=self.current - 10,
            ),
        )
        self.assertEqual(self.rec.finish("operator", *self.clock()), 2)
        status = json.loads((self.folder / "capture.json").read_text())
        self.assertEqual(status["queue_loss_by_topic"], {capture.REQUIRED[1]: 2})
        self.assertEqual([r["count"] for r in self.records() if r["event"] == "queue_loss"], [2])

    def test_writer_lock_exclusive_through_cleanup(self):
        with capture.writer_lock(self.folder):
            self.assertTrue((self.folder / "capture-writer.lock").is_file())
            with self.assertRaises(BlockingIOError):
                with capture.writer_lock(self.folder):
                    self.fail("unexpected second writer")
        with capture.writer_lock(self.folder):
            self.assertTrue((self.folder / "capture-writer.lock").is_file())

    def test_parent_lost_while_ready_is_incomplete(self):
        self.prepare()
        for topic in capture.REQUIRED:
            self.packet(topic)
        self.assertEqual(self.rec.finish("parent_lost", *self.clock()), 2)
        status = json.loads((self.folder / "capture.json").read_text())
        self.assertEqual((status["state"], status["reason"]), ("incomplete", "parent_lost"))
        self.assertTrue(list((self.folder / "raw").glob("*.jsonl.gz")))

    def test_failed_storage_keeps_partial(self):
        self.prepare()
        self.packet(capture.REQUIRED[0])
        with patch.object(capture.os, "fsync", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.rec.finish("time_limit", *self.clock())
        self.rec.abandon()
        self.assertTrue(list((self.folder / "raw").glob("*.partial")))
        self.assertFalse(list((self.folder / "raw").glob("*.jsonl.gz")))


if __name__ == "__main__":
    unittest.main()
