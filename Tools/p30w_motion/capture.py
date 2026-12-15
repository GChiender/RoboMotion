"""Save exact P30W motion telemetry received through a local SSH forwarding port."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time

REQUIRED = ("latentos/imu", "latentos/joint_state", "latentos/joint_command_mit")
SE2 = "latentos/mc/se2_velocity_command"
TOPICS = (*REQUIRED, SE2)
DEFAULT_SDK = Path.home() / ".cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9"


def stamp():
    return time.time_ns(), time.monotonic_ns()


def local_endpoint(value):
    address = re.fullmatch(r"(127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})", value)
    if not address or not 0 < int(address[2]) <= 65535:
        raise ValueError("请指定已核验 SSH 隧道的本机回环地址和端口")
    return value


@contextmanager
def writer_lock(session):
    session = Path(session)
    session.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Never unlink the lockfile. Readers and later processes must lock the same inode.
    flags = os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
    with os.fdopen(os.open(session / "capture-writer.lock", flags, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Ingress:
    """Timestamp and enqueue callbacks in one order, even across concurrent subscribers."""

    def __init__(self, capacity):
        self.items = queue.Queue()
        self.slots = threading.BoundedSemaphore(capacity)
        self.lock = threading.Lock()
        self.drops = {}
        self.open = True

    def _post(self, kind, pair, fields):
        wall, mono = pair
        self.items.put((kind, dict(host_unix_ns=wall, host_mono_ns=mono, **fields)))

    def _flush_losses(self, pair):
        for topic, entry in self.drops.items():
            self._post("queue_loss", pair, dict(topic=topic, **entry))
        self.drops.clear()

    def accept(self, topic, payload):
        with self.lock:
            if not self.open:
                return
            pair = stamp()
            if not self.slots.acquire(blocking=False):
                item = self.drops.setdefault(topic, dict(first_mono_ns=pair[1], count=0))
                item.update(count=item["count"] + 1, last_mono_ns=pair[1])
                return
            self._flush_losses(pair)
            self._post("sample", pair, dict(topic=topic, payload=payload))

    def event(self, kind, **fields):
        with self.lock:
            if self.open:
                pair = stamp()
                self._flush_losses(pair)
                self._post(kind, pair, fields)

    def get(self, timeout):
        kind, fields = self.items.get(timeout=timeout)
        if kind == "sample":
            self.slots.release()
        return kind, fields

    def finish(self):
        with self.lock:
            pair = stamp()
            if self.open:
                self.open = False
                self._flush_losses(pair)
            return pair


class Recording:
    def __init__(self, session, segment_seconds, silence_seconds, clock=stamp):
        self.session = Path(session)
        self.session.mkdir(exist_ok=True, parents=True)
        self.raw = self.session / "raw"
        self.events_path = self.session / "events.jsonl"
        self.status_path = self.session / "capture.json"
        if self.events_path.exists() or self.status_path.exists():
            raise FileExistsError("此会话已有采集文件")
        self.raw.mkdir(mode=0o700)
        self.events = self.events_path.open("x", encoding="utf-8", buffering=1)
        self.segment_ns = int(segment_seconds * 1e9)
        self.silence_ns = int(silence_seconds * 1e9)
        self.wall_start, self.start = clock()
        self.counts = Counter(dict.fromkeys(TOPICS, 0))
        self.losses = Counter()
        self.last_seen = {}
        self.silent = {}
        self.current_sources = set()
        self.connected = False
        self.ready = False
        self.closed_segments = 0
        self.stream = self.handle = None
        self.last_check = self.last_snapshot = self.start
        self.emit(
            "capture_start",
            self.wall_start,
            self.start,
            required_topics=list(REQUIRED),
            optional_topics=[SE2],
            silence_threshold_ms=self.silence_ns / 1e6,
        )
        self.snapshot("recording", self.start)

    def emit(self, event, wall, mono, **fields):
        line = dict(event=event, host_unix_ns=wall, host_mono_ns=mono, **fields)
        self.events.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")

    def snapshot(self, state, mono, **extra):
        content = dict(
            schema_version=1,
            state=state,
            ready=self.ready,
            start_mono_ns=self.start,
            start_unix_ns=self.wall_start,
            updated_mono_ns=mono,
            frames=dict(self.counts),
            last_seen_mono_ns=self.last_seen,
            transport_up=self.connected,
            silent_topics=list(self.silent),
            missing_topics=[t for t in TOPICS if not self.counts[t]],
            queue_loss_by_topic=dict(self.losses),
            closed_segments=self.closed_segments,
            **extra,
        )
        tmp = self.status_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, self.status_path)
        self.last_snapshot = mono

    def check(self, wall, mono, *, force=False):
        self.last_check = mono
        for topic in TOPICS:
            prev = self.last_seen.get(topic, self.start)
            if mono - prev >= self.silence_ns and topic not in self.silent:
                self.silent[topic] = prev
                self.emit(
                    "topic_silent",
                    wall,
                    mono,
                    topic=topic,
                    gap_start_mono_ns=prev,
                    threshold_ms=self.silence_ns / 1e6,
                    had_sample=topic in self.last_seen,
                )
        available = self.connected and all(
            t in self.current_sources and t not in self.silent for t in REQUIRED
        )
        if available != self.ready:
            self.ready = available
            force = True
            print(
                "READY 三路必需话题已收到，可以开始动作。" if available else "等待必需话题恢复。", flush=True
            )
        if force or mono - self.last_snapshot >= 1_000_000_000:
            self.snapshot("recording", mono)

    def transport(self, up, reason, wall, mono):
        self.connected = up
        self.current_sources.clear()
        self.emit("transport_up" if up else "transport_down", wall, mono, reason=reason)
        self.check(wall, mono, force=True)

    def close_segment(self):
        if self.stream is None:
            return
        self.stream.close()
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        self.partial.rename(self.partial.with_suffix(""))
        self.stream = self.handle = None
        self.closed_segments += 1

    def sample(self, wall, mono, topic, payload):
        if self.stream is not None and mono - self.segment_start >= self.segment_ns:
            self.close_segment()
        if self.stream is None:
            self.segment_start = mono
            self.partial = self.raw / f"{self.closed_segments + 1:06d}.jsonl.gz.partial"
            self.handle = self.partial.open("xb")
            self.stream = gzip.GzipFile(fileobj=self.handle, mode="wb", compresslevel=1)
        prev = self.last_seen.get(topic, self.start)
        if mono - prev >= self.silence_ns or mono - self.last_check >= min(self.silence_ns, 50_000_000):
            self.check(wall, mono)
        if topic in self.silent:
            self.emit(
                "topic_resumed",
                wall,
                mono,
                topic=topic,
                gap_start_mono_ns=self.silent.pop(topic),
                gap_end_mono_ns=mono,
            )
        self.stream.write(
            (json.dumps([wall, mono, topic, payload.hex()], separators=(",", ":")) + "\n").encode()
        )
        self.counts[topic] += 1
        self.last_seen[topic] = mono
        self.current_sources.add(topic)
        if not self.ready and self.connected:
            self.check(wall, mono)

    def process(self, kind, fields):
        wall, mono = fields["host_unix_ns"], fields["host_mono_ns"]
        if kind == "sample":
            self.sample(wall, mono, fields["topic"], fields["payload"])
        elif kind == "transport":
            self.transport(fields["up"], fields["reason"], wall, mono)
        elif kind == "queue_loss":
            self.losses[fields["topic"]] += fields["count"]
            self.emit(
                "queue_loss", wall, mono, **{k: v for k, v in fields.items() if not k.startswith("host_")}
            )
        elif kind == "tick":
            self.check(wall, mono)

    def finish(self, reason, wall, mono):
        self.check(wall, mono)
        self.close_segment()
        complete = self.ready and not self.losses and reason != "parent_lost"
        state = "completed" if complete else "incomplete"
        self.ready = False
        self.emit("capture_stop", wall, mono, reason=reason, state=state)
        self.events.flush()
        os.fsync(self.events.fileno())
        self.snapshot(state, mono, reason=reason, stop_unix_ns=wall, stop_mono_ns=mono)
        print(f"{state} 收尾，原始分段 {self.closed_segments}，计数 {dict(self.counts)}", flush=True)
        return 0 if state == "completed" else 2

    def fail(self, error):
        self.ready = False
        wall, mono = stamp()
        try:
            self.emit("capture_stop", wall, mono, state="failed", reason=str(error))
        except OSError:
            pass
        try:
            self.snapshot("failed", mono, reason=str(error), stop_mono_ns=mono, stop_unix_ns=wall)
        except OSError:
            pass

    def abandon(self):
        # Only close handles: a file whose write/fsync failed must retain .partial.
        for handle in [self.stream, self.handle, self.events]:
            if handle:
                try:
                    handle.close()
                except OSError:
                    pass


def receive(zenoh, endpoint, ingress, done):
    config = {
        "mode": "client",
        "connect": {"endpoints": ["tcp/" + endpoint], "timeout_ms": 1200, "exit_on_failure": True},
        "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
        "transport": {"shared_memory": {"enabled": False}},
    }
    last_up = None
    while not done.is_set():
        try:
            with zenoh.open(zenoh.Config.from_json5(json.dumps(config))) as session:
                ingress.event("transport", up=True, reason="session_open")
                last_up = True
                # Keep Zenoh's handles alive until this session closes.
                subscriptions = [
                    session.declare_subscriber(
                        t, lambda sample: ingress.accept(str(sample.key_expr), bytes(sample.payload))
                    )
                    for t in TOPICS
                ]
                while not done.wait(0.1):
                    if session.is_closed() or not list(session.info.transports()):
                        break
                if done.is_set():
                    return
                del subscriptions
        except Exception as error:
            reason = type(error).__name__ + ": " + str(error)[:200]
        else:
            reason = "session_or_forward_disconnected"
        if last_up is not False:
            ingress.event("transport", up=False, reason=reason)
            last_up = False
        done.wait(0.3)


def run(args, zenoh):
    rec = Recording(args.session, args.segment_seconds, args.silence_ms / 1000)
    ingress = Ingress(args.queue_size)
    done = threading.Event()
    stop_reason = []
    worker = threading.Thread(target=receive, args=(zenoh, args.endpoint, ingress, done), daemon=True)

    def cancel(sig, _frame):
        if not stop_reason:
            stop_reason.append(signal.Signals(sig).name)
            done.set()

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    deadline = rec.start + int(args.seconds * 1e9) if args.seconds else None
    try:
        worker.start()
        while not done.is_set():
            if args.parent_pid is not None and os.getppid() != args.parent_pid:
                stop_reason.append("parent_lost")
                break
            if deadline is not None and time.monotonic_ns() >= deadline:
                stop_reason.append("time_limit")
                break
            try:
                rec.process(*ingress.get(0.05))
            except queue.Empty:
                ingress.event("tick")
            if not worker.is_alive() and not done.is_set():
                raise RuntimeError("接收线程意外退出")
        done.set()
        stop_wall, stop_mono = ingress.finish()
        worker.join(timeout=2.5)
        while True:
            try:
                rec.process(*ingress.get(0))
            except queue.Empty:
                break
        return rec.finish(stop_reason[0], stop_wall, stop_mono)
    except Exception as exc:
        done.set()
        ingress.finish()
        rec.fail(exc)
        print(f"采集失败，保留分段原件：{exc}", file=sys.stderr)
        return 2
    finally:
        rec.abandon()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--endpoint", required=True, type=local_endpoint)
    parser.add_argument("--seconds", type=float, default=0, help="自采集进程启动计时，0 等待 Ctrl+C")
    parser.add_argument("--segment-seconds", type=float, default=20)
    parser.add_argument("--silence-ms", type=float, default=100, help="接收侧单话题无帧事件阈值")
    parser.add_argument("--queue-size", type=int, default=16384)
    parser.add_argument("--parent-pid", type=int, help="拥有此采集的父进程 PID，父进程退出时收尾")
    args = parser.parse_args()
    if (
        not all(math.isfinite(x) for x in (args.seconds, args.segment_seconds, args.silence_ms))
        or args.seconds < 0
        or args.segment_seconds < 0.001
        or args.silence_ms < 1
        or args.queue_size < 1
    ):
        parser.error("秒数须非负，分段、无帧阈值和队列长度须为正")
    if args.parent_pid is not None and args.parent_pid < 1:
        parser.error("--parent-pid 须为有效正整数")
    os.umask(0o077)
    if "P30_SDK" in os.environ or DEFAULT_SDK.is_dir():
        sys.path.insert(0, os.environ.get("P30_SDK", str(DEFAULT_SDK)))
    try:
        import zenoh

        with writer_lock(args.session):
            return run(args, zenoh)
    except (OSError, ImportError) as error:
        print(f"无法启动或收尾只读采集：{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
