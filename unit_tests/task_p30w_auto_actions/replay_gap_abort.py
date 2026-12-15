"""Replay the directed receiver's buffered journal in isolation on recorded control cycles."""
import argparse
import bisect
import hashlib
import json
import mmap
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_edges import DirectedEdgeGuard
from auto_action_turn import execute_turn

MS = 1_000_000
EDGE = struct.Struct("<BQQQQQQ")
FLUSH_NS = 200 * MS


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Recording:
    def __init__(self, trial):
        meta = json.loads((trial / "trial.json").read_bytes())
        journal = (trial / "commands.jsonl").read_bytes()
        self.name, self.uuid = meta["name"], meta["run_uuid"]
        self.start = meta["result"]["start_mono_ns"]
        self.end = meta["result"]["end_mono_ns"]
        source = trial.parents[1] / meta["source"]
        self.schema = (source / "session.json").read_bytes()
        schema = json.loads(self.schema)
        assert schema["capture_id"] == meta["source_capture_id"] and schema["parent_capture_id"] == meta["capture_id"]
        self.ticks = []
        group = []
        for event in map(json.loads, journal.splitlines()):
            group.append(event)
            if event["event"] != "sent":
                continue
            if event["phase"] == "abort":
                self.actual_abort = event["host_mono_ns"]
                break
            self.ticks.append(group)
            group = []
        edge_file = source / "接收边沿.bin"
        with edge_file.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mem:
            index = range(len(mem) // EDGE.size)
            def host(i):
                return EDGE.unpack_from(mem, i * EDGE.size)[-1]
            lo = bisect.bisect_left(index, self.start - 1_000 * MS, key=host)
            hi = bisect.bisect_right(index, self.end + 1_000 * MS, key=host)
            self.raw = mem[lo * EDGE.size:hi * EDGE.size]
        self.host = [r[-1] for r in EDGE.iter_unpack(self.raw)]
        assert self.host == sorted(self.host)
        self.digest = dict(journal=digest(journal), trial=digest((trial / "trial.json").read_bytes()),
                           edge_byte_offset=lo * EDGE.size, edge_bytes=len(self.raw), edge_sha256=digest(self.raw),
                           schema=digest(self.schema), writer_sha256=digest((source / "接收.py").read_bytes()))
        gaps = [json.loads(row) for row in (trial / "data/缺口.jsonl").read_bytes().splitlines()]
        self.first_fault = min((g["host_ns"] for g in gaps if g["kind"] == "telemetry_interval"
                                and self.start <= g["host_ns"] <= self.actual_abort), default=None)


class PublishedJournal:
    """Model a 200 ms periodic writer check after a write, plus BufferedWriter spill on overflow."""
    def __init__(self, t, phase_ms, buf_kib, writer_delay_ms, directory):
        self.t = t
        self.file = directory / "接收边沿.bin"
        self.file.touch()
        (directory / "session.json").write_bytes(t.schema)
        self.times, self.ends = [], []
        last_flush = t.host[0] - phase_ms * MS
        pending = 0
        for n, host in enumerate(t.host, 1):
            if (n - pending) * EDGE.size > 1024 * buf_kib:
                self.times.append(host + writer_delay_ms * MS)
                self.ends.append(n - 1)
                pending = n - 1
            if host - last_flush >= FLUSH_NS:
                self.times.append(host + writer_delay_ms * MS)
                self.ends.append(n)
                last_flush, pending = host, n
        self.written = 0

    def publish(self, now):
        index = bisect.bisect_right(self.times, now)
        end = self.ends[index-1] if index else 0
        if end > self.written:
            with self.file.open("ab", buffering=0) as output:
                output.write(self.t.raw[self.written * EDGE.size:end * EDGE.size])
            self.written = end

    def visible_at(self, host):
        n = bisect.bisect_left(self.t.host, host)
        assert self.t.host[n] == host
        return self.times[bisect.bisect_left(self.ends, n + 1)]


class ControllerReplay:
    """Inject each historical tick's observations, exposing no real command endpoint."""
    def __init__(self, t):
        self.t, self.i, self.now = t, 0, t.start
        self.echo = None
        self.new_zero = None
        self.commands = []

    def monotonic_ns(self):
        return self.now

    time_ns = monotonic_ns

    def sleep(self, seconds):
        self.now += round(seconds * 1_000_000_000)
        if self.new_zero is None:
            self.i += 1
            self.now = max(self.now, self.t.ticks[self.i][0]["host_mono_ns"])

    def latest_imu(self):
        for r in self.t.ticks[self.i]:
            if r["event"] == "turn_imu":
                return tuple(r[k] for k in ("receive_mono_ns","board_ns","yaw_rad","gyro_z_rad_s"))

    def turn_arbiter_samples(self):
        rows = [tuple(r[k] for k in ("receive_mono_ns","x","y","yaw")) for r in self.t.ticks[self.i]
                if r["event"] == "arbiter_sample"]
        if rows:
            self.echo = rows[-1]
        return rows, self.echo

    def turn_imu_window(self, board):
        raise AssertionError("004 ended before fine release")

    def log(self, event):
        if event["event"] == "send_attempt" and event["phase"] != "abort":
            actual = next(r for r in self.t.ticks[self.i] if r["event"] == "send_attempt")
            self.now = max(self.now, actual["host_mono_ns"])

    def send(self, x, y, yaw):
        assert x == y == 0
        if yaw == 0 and (self.new_zero is not None or any(self.commands)):
            if self.new_zero is None:
                self.new_zero = self.now
        else:
            assert self.t.ticks[self.i][-1]["yaw"] == yaw
        self.commands.append(yaw)


def scenario(t, phase, buffer, delay, path):
    with tempfile.TemporaryDirectory(dir=path) as name:
        directory = Path(name)
        journal = PublishedJournal(t, phase, buffer, delay, directory)
        sim = ControllerReplay(t)
        journal.publish(sim.now)
        guard = DirectedEdgeGuard(directory, t.start, clock_ns=sim.monotonic_ns)
        def check():
            journal.publish(sim.now)
            guard.check()

        if t.first_fault is None:
            # Replay opening, regular checks and pre-positive checks through the last
            # normal control cycle. A previous angle abort is independent of the guard.
            for group in t.ticks:
                sim.now = group[0]["host_mono_ns"]
                check()
                if group[-1]["yaw"]:
                    sim.now = next(r["host_mono_ns"] for r in group if r["event"] == "send_attempt")
                    check()
            return
        try:
            sim.now = max(sim.now,t.ticks[0][0]["host_mono_ns"])
            execute_turn("原地左转60度", sim, lambda: None, sim.log, clock=sim, turn_rate=.18,
                         settled_angle="settled_angle_v2", check_edges=check)
        except ValueError as exc:
            reason = str(exc)
            if f"host_ns={t.first_fault} " in reason:
                evidence_host = t.first_fault
            elif "topic_silent" in reason:
                topic = reason.split()[2]
                last = int(reason.split("host_ns=")[1].split()[0])
                evidence_host = int(reason.split("latest_ns=")[1])
                topic_index = json.loads(t.schema)["topic_order"].index(topic)
                next_packet = next(r for r in EDGE.iter_unpack(t.raw) if r[0] == topic_index and r[-1] > last)
                assert last < evidence_host < next_packet[-1] and next_packet[-1] - last > 20 * MS
                assert abs(next_packet[-1] - t.first_fault) < MS
            else:
                raise
        else:
            raise AssertionError("missing recorded gap abort")
        assert sim.new_zero is not None and sim.commands[-6:] == [0.0]*6
        published = journal.visible_at(evidence_host)
        assert published <= sim.new_zero < t.actual_abort
        return dict(phase_ms=phase, buffer_kib=buffer, modeled_writer_delay_ms=delay,
                    visible_evidence_host_ns=evidence_host, fault_visible_after_ms=(published-t.first_fault)/MS,
                    first_mock_sdk_zero_after_ms=(sim.new_zero-t.first_fault)/MS,
                    visible_to_mock_sdk_zero_ms=(sim.new_zero-published)/MS,
                    simulated_nonzero_count=sum(bool(v) for v in sim.commands),
                    zero_submissions=6, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    motion_dir = Path(__file__).resolve().parents[2] / "Tools/p30w_motion"
    report = dict(controller_sha256={f:digest((motion_dir / f).read_bytes())
                                     for f in ("auto_action_turn.py","auto_action_edges.py")},
                  method="Original per-topic receive times, recorded control-tick observations and send-attempt timestamps. "
                  "Trial 004 runs the production execute_turn and DirectedEdgeGuard against a temporary append-only file. "
                  "Each tick uses its earliest logged observation as a check-time proxy and its recorded send attempt "
                  "for the second check. Unlogged intra-tick cost, file-publication time and real SDK/actuation are unmeasured. "
                  "The original broad health/owner/recorder check is held healthy to isolate the incremental guard. "
                  "The 002/003 controls replay the same guard at recorded checks until their separate angle abort. "
                  "Latencies reference first recorded interval violation at packet arrival; negative evidence visibility "
                  "means a continuing stream's last published record already proved a different topic was silent. "
                  "The mock SDK takes zero time to accept the aborted send: no physical stop latency is inferred.",
                  buffer_model="Actual writer buffer 128 KiB; 32/64 KiB are alternatives. Periodic flush after "
                  "processing a packet at >=200ms since the previous timer flush. Sweep phase in 5ms steps. "
                  "Baseline assumes negligible writer queue lag; a constant 60ms additional delay is a sensitivity scenario.",
                  trials={})
    with tempfile.TemporaryDirectory() as name:
        for i in (2,3,4):
            t = Recording(args.session / f"自动补录/原地左转60度_{i:03}")
            row = dict(run_uuid=t.uuid, inputs=t.digest, native_fault_host_ns=t.first_fault)
            assert (t.first_fault is not None) == (i == 4)
            nominal = [scenario(t, phase, 128, 0, name) for phase in range(0,200,5)]
            if i == 4:
                alternatives = [scenario(t, phase, buffer, delay, name) for buffer,delay in ((32,0),(64,0),(128,60))
                                for phase in range(0,200,5)]
                def bounds(rows, key):
                    return [min(r[key] for r in rows), max(r[key] for r in rows)]
                row.update(actual_first_abort_submit_delay_ms=(t.actual_abort-t.first_fault)/MS, nominal=nominal,
                           sensitivity=alternatives,
                           modeled_nominal_zero_ms=bounds(nominal,"first_mock_sdk_zero_after_ms"),
                           modeled_nominal_visibility_ms=bounds(nominal,"fault_visible_after_ms"),
                           modeled_60ms_backlog_zero_ms=bounds(alternatives[-40:],"first_mock_sdk_zero_after_ms"))
            else:
                row.update(regular_control_ticks=len(t.ticks), phases=len(nominal), false_gap_count=0)
            report["trials"][t.name] = row
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
