"""Synthetic codec packets. No network, subscriber, hardware or blind sessions."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Tools/p30w_motion/tests"))
from test_prepare import frame, NAMES, STATE, TARGET
from raw_input import ingest


class Ingest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.session = Path(temp.name) / "session"
        self.out = self.session.parent / "out"
        self.raw = self.session / "raw"
        self.raw.mkdir(parents=True)
        self.urdf = self.session.parent / "test.urdf"
        self.urdf.write_bytes(b"<robot/>")
        self.meta = dict(source_kind="synthetic", capture_id="a"*32, device="P30W-C0-HW0D3",
                         urdf=str(self.urdf), urdf_sha256=hashlib.sha256(self.urdf.read_bytes()).hexdigest())
        self.rows = [[frame("imu", 111, 10), frame("cmd", 112, 10), frame("target", 112, 11)],
                     [frame("state", 112, 11), frame("imu", 110, 12, 4), frame("state", 112, 13)]]
        self.cap = dict(state="completed", closed_segments=2,
                        frames=Counter(r[2] for group in self.rows for r in group))
        self.metadata()
        self.write(1)
        self.write(2)

    def metadata(self):
        for name, obj in [("session", self.meta), ("capture", self.cap)]:
            (self.session / (name+".json")).write_text(json.dumps(obj))

    def write(self, index, newline=True):
        with gzip.open(self.raw/f"{index:06d}.jsonl.gz", "wt") as f:
            f.write("\n".join(map(json.dumps, self.rows[index-1])) + ("\n" if newline else ""))

    def journal(self, name, entries):
        (self.session / (name+".jsonl")).write_text("".join(json.dumps(e)+"\n" for e in entries))

    def reject(self):
        with self.assertRaises((ValueError, OSError, EOFError)):
            ingest(self.session, self.out)
        self.assertFalse(self.out.exists())

    def test_native_order_board_reset_and_all_channels(self):
        record = ingest(self.session, self.out)
        self.assertEqual(record.get("frames"), self.cap["frames"])
        self.assertFalse(record["intervals_known"])
        self.assertEqual(record["intervals"], [])
        with np.load(self.out/"native.npz", allow_pickle=False) as data:
            self.assertEqual(data["joint_names"].tolist(), list(NAMES))
            self.assertEqual(data["target_fields"].tolist(), list(TARGET))
            self.assertEqual(data["imu_fields"].tolist(), "ax ay az wx wy wz qx qy qz qw".split())
            for key in ("q", "dq", "tau", *STATE[3:]):
                np.testing.assert_array_equal(data[key], np.tile(range(16), (2, 1)))
            np.testing.assert_array_equal(data["raw_target"], np.tile(np.arange(16)[:, None], (1, 1, 7)))
            self.assertEqual(data["raw_imu"][:, 0].tolist(), [1., 4.])
            self.assertEqual(data["raw_imu_send_ns"].tolist(), [111, 110])
            self.assertEqual(data["send_ns"].tolist(), [112, 112])
            self.assertEqual(data["raw_imu_order"].tolist(), [0, 4])
            self.assertEqual(data["raw_target_order"].tolist(), [2])
            self.assertEqual(data["state_order"].tolist(), [3, 5])
            self.assertEqual(data["raw_imu_shard"].tolist(), [1, 2])
            self.assertEqual(data["state_shard"].tolist(), [2, 2])
            for p in ("", "raw_imu_", "raw_target_"):
                np.testing.assert_array_equal(data[p+"rx_ns"], data[p+"mono_ns"] + 10_000_000_000)

    def test_hashes_and_gap_inventory(self):
        self.journal("events", [dict(event="capture_start",host_mono_ns=9),
                                dict(event="transport_down",host_mono_ns=11),
                                dict(event="capture_stop",state="completed",host_mono_ns=14)])
        self.journal("tunnel", [dict(event="ssh_down",host_mono_ns=11),
                                dict(event="ssh_up",host_mono_ns=12)])
        record = ingest(self.session, self.out)
        self.assertTrue(record.get("intervals_known"))
        self.assertEqual(record, json.loads((self.out/"source.json").read_bytes()))
        for k, v in self.meta.items():
            self.assertEqual(record[k], v)
        self.assertEqual(record["intervals"], [
            dict(kind="ssh_outage",topic=None,start_mono_ns=11,end_mono_ns=12),
            dict(kind="transport_outage",topic=None,start_mono_ns=11,end_mono_ns=None)])
        self.assertEqual(record["sha256"], {str(p.relative_to(self.session)): hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in self.session.rglob("*") if p.is_file()})
        self.assertEqual(record["native_sha256"], hashlib.sha256((self.out/"native.npz").read_bytes()).hexdigest())

    def test_regression_inside_file(self):
        self.rows[0][-1][1] = 8
        self.write(1)
        self.reject()

    def test_regression_between_files(self):
        self.rows[1][0][1] = 9
        self.write(2)
        self.reject()

    def test_torn_row(self):
        self.write(2, newline=False)
        self.reject()

    def test_compressed_truncation(self):
        p = self.raw/"000002.jsonl.gz"
        p.write_bytes(p.read_bytes()[:-3])
        self.reject()

    def test_unrecognized_topic_between_valid_rows(self):
        self.rows[0].insert(1, [10, 10, "unknown", "01"])
        self.write(1)
        self.reject()

    def test_damaged_payload(self):
        self.rows[1][0][3] += "00"
        self.write(2)
        self.reject()

    def test_missing_segment(self):
        (self.raw/"000002.jsonl.gz").rename(self.raw/"000003.jsonl.gz")
        self.reject()

    def test_partial_exists(self):
        (self.raw/"000003.jsonl.gz.partial").touch()
        self.reject()

    def test_bad_count(self):
        self.cap["frames"]["latentos/imu"] += 1
        self.metadata()
        self.reject()

    def test_unfinished(self):
        self.cap["state"] = "incomplete"
        self.metadata()
        self.reject()

    def test_bad_events(self):
        self.journal("events", [dict(event="capture_start",host_mono_ns=9),
                                dict(event="capture_stop",state="failed",host_mono_ns=14)])
        self.reject()

    def test_no_overwrite(self):
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            ingest(self.session, self.out)
        self.assertFalse(list(self.out.iterdir()))

    def test_hardlink_outside_old_session(self):
        (self.session.parent/"copy").hardlink_to(self.raw/"000001.jsonl.gz")
        self.reject()

    def test_symlink(self):
        first = self.raw/"000001.jsonl.gz"
        first.rename(self.session.parent/"alias")
        first.symlink_to(self.session.parent/"alias")
        self.reject()

    def test_closed_capture_only_layout_on_synthetic_packets(self):
        # Emulate an already admitted capture's on-disk layout in a temporary directory only.
        self.meta.update(source_kind="real", capture_only=True)
        self.cap.update(reason="SIGINT", ready=False, start_mono_ns=9, stop_mono_ns=14,
                        last_seen_mono_ns={r[2]: r[1] for rows in self.rows for r in rows})
        self.metadata()
        self.journal("events", [dict(event="capture_start", host_mono_ns=9),
                                dict(event="capture_stop", state="completed", host_mono_ns=14, reason="SIGINT")])
        self.journal("tunnel", [dict(event="ssh_up", host_mono_ns=8)])
        record = ingest(self.session, self.out)
        self.assertEqual(record["closed_segments"], 2)
        self.assertEqual((record["first_closed_mono_ns"], record["last_closed_mono_ns"]), (10, 13))
        self.assertTrue(record["intervals_known"])
        self.assertEqual(record["intervals"], [])

    def test_optional_se2_absent_with_open_silence(self):
        se2 = self.rows[0].pop(1)[2]
        self.write(1)
        del self.cap["frames"][se2]
        self.cap.update(missing_topics=[se2], silent_topics=[se2])
        self.metadata()
        self.journal("events", [dict(event="capture_start", host_mono_ns=9),
                                dict(event="topic_silent", topic=se2, host_mono_ns=12, gap_start_mono_ns=9),
                                dict(event="capture_stop", state="completed", host_mono_ns=14)])
        record = ingest(self.session, self.out)
        self.assertEqual(record["intervals"], [
            dict(kind="topic_silent", topic=se2, start_mono_ns=10, end_mono_ns=None)])
        with np.load(self.out/"native.npz", allow_pickle=False) as data:
            self.assertEqual(data["raw_target_order"].tolist(), [1])

    def test_session_child(self):
        self.meta["parent_capture_id"] = "b"*32
        self.metadata()
        self.reject()

    def test_capture_still_writing(self):
        (self.session/"capture.tmp").touch()
        self.reject()

    def test_truncated_capture_clock(self):
        self.cap["stop_mono_ns"] = 12
        self.metadata()
        self.reject()

    def test_stale_last_seen(self):
        self.cap["last_seen_mono_ns"] = {"latentos/imu": 10}
        self.metadata()
        self.reject()

    def test_required_topic_not_ready_at_shutdown(self):
        self.cap["silent_topics"] = ["latentos/joint_state"]
        self.metadata()
        self.reject()

    def test_terminal_timestamp_mismatch(self):
        self.cap["stop_mono_ns"] = 15
        self.metadata()
        self.journal("events", [dict(event="capture_start", host_mono_ns=9),
                                dict(event="capture_stop", state="completed", host_mono_ns=14)])
        self.reject()

    def test_output_inside_input(self):
        self.out = self.session/"result"
        self.reject()
