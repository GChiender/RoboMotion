"""Bounded, buffered receiver input for the motion-time gap guard."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_edges import DirectedEdgeGuard

MS = 1_000_000
EDGE = struct.Struct("<BQQQQQQ")
FIELDS = ["topic_index", "sequence", "board_send_realtime_ns", "board_callback_monotonic_ns",
          "host_kernel_realtime_ns", "host_receive_realtime_ns", "host_receive_monotonic_ns"]
TOPICS = ["latentos/imu", "latentos/joint_state", "latentos/joint_command_mit"]


def record(topic, seq, host_ms, board_ms=None):
    host = host_ms * MS
    board = (board_ms if board_ms is not None else host_ms) * MS
    return EDGE.pack(topic, seq, board + 10**18, board, host + 10**18, host + 10**18, host)


class ActionEdges(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.path = self.source / "接收边沿.bin"
        self.meta = self.source / "session.json"
        self.meta.write_text(json.dumps(dict(edge_struct=EDGE.format, edge_fields=FIELDS, topic_order=TOPICS)))
        self.path.write_bytes(b"".join(record(k, 10, 990) for k in range(3)))
        self.now = 1000 * MS

    def guard(self, start=None):
        return DirectedEdgeGuard(self.source, self.now if start is None else start, clock_ns=lambda: self.now)

    def append(self, *parts):
        with self.path.open("ab") as stream:
            stream.writelines(parts)

    def test_completed_gap_from_start_predecessor_is_latched(self):
        guard = self.guard()
        self.append(record(0, 11, 1020, 995))
        self.now = 1130 * MS
        with self.assertRaisesRegex(ValueError, r"host_gap.*latentos/imu.*host_ns=1020000000"):
            guard.check()
        self.append(record(0, 12, 1021, 1000))
        with self.assertRaisesRegex(ValueError, "host_gap"):
            guard.check()

    def test_ignores_finished_pre_action_gap_but_reads_early_motion_history(self):
        self.append(*(record(k, 25, 1190) for k in range(3)))
        self.now = 1210 * MS
        guard = self.guard(start=1200 * MS)
        guard.check()
        self.append(record(1, 26, 1201, 1195))
        with self.assertRaisesRegex(ValueError, "board_gap.*joint_state"):
            self.guard(start=1200 * MS)

    def test_buffered_record_age_and_exclusive_timeout_boundary(self):
        guard = self.guard()
        self.now = (990+200)*MS
        guard.check()
        self.now = (990+300)*MS
        guard.check()
        self.now += 1
        with self.assertRaisesRegex(ValueError, "publication_stale"):
            guard.check()

    def test_partial_append_read_once_and_equal_clock_limits(self):
        guard = self.guard()
        self.now = 1010*MS
        packed = record(0, 11, 1010, 1000)
        self.append(packed[:13])
        guard.check()
        self.append(packed[13:],record(1,11,1010,994),record(2,11,1010,994))
        guard.check()
        guard.check()
        self.now += 1*MS
        self.append(record(2,12,1011,999))
        with self.assertRaisesRegex(ValueError, "board_gap.*joint_command_mit"):
            guard.check()

    def test_no_motion_without_three_prior_rows_or_current_clock(self):
        self.path.write_bytes(record(0, 3, 990))
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.guard()
        self.path.write_bytes(b"".join(record(k,4,1009) for k in range(3)))
        with self.assertRaises(ValueError):
            self.guard()

    def test_sequence_break_even_at_fresh_last_timestamp(self):
        guard = self.guard()
        self.append(record(0, 12, 1000, 995))
        with self.assertRaisesRegex(ValueError, "sequence_gap.*seq=12"):
            guard.check()

    def test_replaced_truncated_or_rewritten_file(self):
        guard = self.guard()
        self.path.rename(self.source/"old")
        self.path.write_bytes((self.source/"old").read_bytes())
        with self.assertRaisesRegex(ValueError,"replaced"):
            guard.check()
        guard = self.guard()
        before = self.path.read_bytes()
        self.path.write_bytes(before[:-EDGE.size])
        with self.assertRaisesRegex(ValueError,"truncated"):
            guard.check()
        self.path.write_bytes(before)
        guard = self.guard()
        self.path.write_bytes(before[:-EDGE.size]+record(2, 77, 990))
        with self.assertRaisesRegex(ValueError,"rewritten"):
            guard.check()

    def test_schema_mismatch_and_invalid_row(self):
        guard = self.guard()
        self.append(record(17, 144, 1000))
        with self.assertRaisesRegex(ValueError,"invalid_record"):
            guard.check()
        d = json.loads(self.meta.read_text())
        d["topic_order"].reverse()
        self.meta.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"schema"):
            self.guard()

    def test_complete_batch_with_one_missing_topic(self):
        guard = self.guard()
        for index in range(1,12):
            ms = 990+index*2
            self.append(record(2,index+10,ms),record(1,index+10,ms))
        self.now = 1120*MS
        with self.assertRaisesRegex(ValueError,"topic_silent.*latentos/imu"):
            guard.check()

    def test_open_rejects_unresolved_prestart_silence(self):
        # The latest visible batch happened entirely before the arming time.
        # The missing stream has not recovered when a new action is requested.
        self.now = 1130 * MS
        for index in range(1, 13):
            ms = 990 + index * 2
            self.append(record(2, index+10, ms), record(1, index+10, ms))
        with self.assertRaisesRegex(ValueError, "topic_silent.*latentos/imu"):
            self.guard()

    def test_future_or_reversed_clock_does_not_hide_motion_fault(self):
        guard = self.guard()
        self.append(record(0, 11, 1001, 995))
        with self.assertRaisesRegex(ValueError, "future_edge_clock"):
            guard.check()

        self.now = 1010 * MS
        guard = self.guard(start=1000 * MS)
        self.append(record(1, 11, 999, 992))
        with self.assertRaisesRegex(ValueError, "host_clock_reversed"):
            guard.check()

    def test_reader_backlog_fails_closed_without_decoding_unbounded_input(self):
        guard = self.guard()
        self.append(record(0, 11, 1000, 995) * 4097)
        with self.assertRaisesRegex(ValueError, "reader_backlog"):
            guard.check()

    def test_topic_reverses_host_or_board_clock(self):
        guard = self.guard()
        self.append(record(0,11,1000,990))
        with self.assertRaisesRegex(ValueError,"board_gap.*latentos/imu"):
            guard.check()


if __name__ == "__main__":
    unittest.main()
