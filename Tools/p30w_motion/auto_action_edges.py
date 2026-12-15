"""Incrementally check the directed P30W receiver's append-only edge journal."""
import json
import os
from pathlib import Path
import stat
import struct
import time


EDGE = struct.Struct("<BQQQQQQ")
TOPICS = ("latentos/imu", "latentos/joint_state", "latentos/joint_command_mit")
FIELDS = ("topic_index", "sequence", "board_send_realtime_ns", "board_callback_monotonic_ns",
          "host_kernel_realtime_ns", "host_receive_realtime_ns", "host_receive_monotonic_ns")
BOARD_LIMIT_NS = (10_000_000, 4_000_000, 4_000_000)
HOST_LIMIT_NS = 20_000_000
# The existing writer publishes buffered edges about every 200 ms. A 20 ms
# packet-interval limit applies to stamped records, not to file visibility.
PUBLICATION_LIMIT_NS = 300_000_000
# ~3.4 s at the nominal aggregate 1200 Hz. A delayed controller fails closed
# instead of reading an unbounded backlog on a command deadline.
MAX_RECORDS = 4096


def _require(ok, reason):
    if not ok:
        raise ValueError(f"定向遥测边沿 {reason}")


class DirectedEdgeGuard:
    """Arm before motion. check() latches the first failure for this trial."""

    def __init__(self, source, after_ns, *, clock_ns=time.monotonic_ns):
        source = Path(source)
        try:
            meta = json.loads((source / "session.json").read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"定向遥测边沿 schema: {exc}") from exc
        _require(isinstance(meta, dict) and meta.get("edge_struct") == EDGE.format
                 and meta.get("edge_fields") == list(FIELDS)
                 and meta.get("topic_order") == list(TOPICS), "schema")
        _require(type(after_ns) is int and 0 < after_ns <= clock_ns(), "invalid_start_clock")
        self.after_ns = after_ns
        self.clock_ns = clock_ns
        self.path = source / "接收边沿.bin"
        self.last = [None] * len(TOPICS)
        self.watermark = 0
        self.identity = None
        self.size = 0
        self.offset = 0
        self.anchor = b""
        self.fault = None
        self.check()

    def _new_bytes(self):
        # Nonblocking open even for a mistakenly substituted FIFO. Pinned by
        # device/inode; a truncate-and-regrow also has to match our last edge.
        with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as stream:
            info = os.fstat(stream.fileno())
            _require(stat.S_ISREG(info.st_mode), "not_regular_file")
            identity = (info.st_dev, info.st_ino)
            complete = info.st_size - info.st_size % EDGE.size
            if self.identity is None:
                self.identity = identity
                self.offset = max(0, complete - MAX_RECORDS * EDGE.size)
            else:
                _require(identity == self.identity, "file_replaced")
                _require(info.st_size >= self.size, "file_truncated")
            length = complete - self.offset
            _require(0 <= length <= MAX_RECORDS * EDGE.size, "reader_backlog")
            stream.seek(self.offset - len(self.anchor))
            sample = stream.read(length + len(self.anchor))
            _require(len(sample) == length + len(self.anchor), "short_read")
            _require(sample.startswith(self.anchor), "file_rewritten")
            data = sample[len(self.anchor):]
            if length:
                self.anchor = data[-EDGE.size:]
            self.size = info.st_size
            self.offset = complete
            return data

    def _sample(self, topic, seq, board, callback, kernel, wall, host):
        _require(topic < len(TOPICS) and min(board, callback, kernel, wall, host) > 0, "invalid_record")
        active = host >= self.after_ns or self.watermark >= self.after_ns
        previous = self.last[topic]
        if active:
            _require(previous is not None, f"missing_baseline {TOPICS[topic]}")
            pseq, pboard, phost = previous
            db, dh = board - pboard, host - phost
            reason = None
            if host < self.watermark:
                reason = "host_clock_reversed"
            elif seq != pseq + 1:
                reason = "sequence_gap"
            elif not 0 <= dh <= HOST_LIMIT_NS:
                reason = "host_gap"
            elif not 0 < db <= BOARD_LIMIT_NS[topic]:
                reason = "board_gap"
            if reason:
                raise ValueError(f"定向遥测边沿 {reason} {TOPICS[topic]} seq={seq} "
                                 f"board_ns={board} host_ns={host} board_dt_ns={db} host_dt_ns={dh}")
        self.last[topic] = seq, board, host
        self.watermark = host

    def check(self):
        if self.fault:
            raise ValueError(self.fault)
        try:
            for fields in EDGE.iter_unpack(self._new_bytes()):
                self._sample(*fields)
            now = self.clock_ns()
            _require(0 <= self.watermark <= now, "future_edge_clock")
            for topic, sample in zip(TOPICS, self.last):
                _require(sample is not None, f"missing_baseline {topic}")
                host = sample[2]
                if self.watermark - host > HOST_LIMIT_NS:
                    raise ValueError(f"定向遥测边沿 topic_silent {topic} host_ns={host} latest_ns={self.watermark}")
                if now - host > PUBLICATION_LIMIT_NS:
                    raise ValueError(f"定向遥测边沿 publication_stale {topic} host_ns={host} age_ns={now-host}")
        except (OSError, ValueError) as exc:
            self.fault = str(exc) or "定向遥测边沿 read_failure"
            raise ValueError(self.fault) from exc
