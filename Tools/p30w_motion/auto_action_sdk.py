"""Original LatentOS SDK on the specific SSH tunnel owned by an active P30W recording."""

from contextlib import ExitStack, contextmanager
from collections import deque
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import select
import struct
import sys
import tempfile
import threading
import time
import uuid
import zlib

DEVICE = "P30W-C0-HW0D3"
CANDIDATE = "latentos/mc/cmd_candidate/sdk"
SELECTED = "latentos/mc/se2_velocity_command"
IMU = "latentos/imu"
IMU_FRESH_NS = 150_000_000
TURN_ARBITER_CAPACITY = 64
TURN_IMU_WINDOW_NS = 500_000_000
STOCK_SITE = (
    Path.home() / "Workspace/Obsedian/RoboDogCV/文档/02_SDK与板端通信/巡检与接入工程/"
    "work/day1/installed/versions/sdk_python/1.1.0/python/site-packages"
)
CODEC = Path.home() / ".cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9"


def load_vendor():
    """Import the installed 1.1.0 Python SDK; importing alone opens no transport."""
    site = Path(os.environ.get("P30W_VENDOR_SITE", STOCK_SITE))
    codec = Path(os.environ.get("P30_SDK", CODEC))
    if (
        not (site / "latentos_sdk/client.py").is_file()
        or not (codec / "latentos/codec").is_dir()
    ):
        raise RuntimeError(
            "缺少原厂 SDK 或板端 codec，请核对 P30W_VENDOR_SITE 和 P30_SDK。"
        )
    for path in (codec, site):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from latentos_sdk import Client, QueryOptions
    import latentos_sdk
    import zenoh

    if (
        metadata.version("latentos-sdk") != "1.1.0"
        or metadata.version("eclipse-zenoh") != "1.9.0"
        or Path(latentos_sdk.__file__).resolve().parent.parent != site.resolve()
        or not hasattr(zenoh, "open")
    ):
        raise RuntimeError(
            "控制程序需要已核对的 latentos-sdk 1.1.0 / eclipse-zenoh 1.9.0。"
        )
    return Client, QueryOptions


def lock_owner(path):
    """Read the kernel's exclusive flock owner for this particular inode."""
    st = path.stat()
    key = os.major(st.st_dev), os.minor(st.st_dev), st.st_ino
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]:
            continue
        major, minor, ino = fields[5].split(":")
        if (int(major, 16), int(minor, 16), int(ino)) == key:
            return int(fields[4])
    raise RuntimeError(f"本场采集锁未由运行中的进程持有：{path.name}")


def pinned_ssh(proc, settings):
    args = proc.cmdline()
    options = {args[n + 1] for n, value in enumerate(args[:-1]) if value == "-o"}
    pins = {
        "StrictHostKeyChecking=yes",
        "GlobalKnownHostsFile=/dev/null",
        "HostKeyAlgorithms=ssh-ed25519",
        "HostKeyAlias=" + settings["host_key_alias"],
        "UserKnownHostsFile=" + settings["known_hosts"],
    }
    peers = {settings["user"] + "@" + host for host in settings["hosts"]}
    return (
        Path(proc.exe()) == Path("/usr/bin/ssh")
        and "-M" in args
        and "-N" in args
        and pins <= options
        and args[-1] in peers
    )


@contextmanager
def verified_endpoint(session):
    """Tie discovery to both recorder locks, its connected socket and the pinned SSH listener."""
    import psutil

    session = Path(session).resolve(strict=True)
    info = json.loads((session / "session.json").read_text())
    if (
        info.get("transport") != "pinned_ssh"
        or info.get("source_kind") != "real"
        or info.get("device") != DEVICE
        or info.get("boot_id")
        != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    ):
        raise RuntimeError("本场不是本次开机经指纹核验的 P30W 有线采集。")
    cfg = Path(
        os.environ.get(
            "P30W_MOTION_CONFIG", Path.home() / ".config/robodog-lab/p30w-motion.json"
        )
    )
    settings = json.loads(cfg.read_text())
    if settings.get("device_name") != DEVICE:
        raise RuntimeError("站点配置的设备与采集场次不符。")

    owner = psutil.Process(lock_owner(session / "record.lock"))
    writer = psutil.Process(lock_owner(session / "capture-writer.lock"))
    args = writer.cmdline()
    if writer.ppid() != owner.pid or "--endpoint" not in args:
        raise RuntimeError("无法把遥测接收进程绑定到本场采集进程。")
    endpoint = args[args.index("--endpoint") + 1]
    host, port = endpoint.split(":")
    if host != "127.0.0.1" or not 0 < int(port) < 65536:
        raise RuntimeError("采集端点不是有效的本机 SSH 转发地址。")
    address = (host, int(port))
    if not any(
        c.status == "ESTABLISHED" and c.raddr == address
        for c in writer.connections("tcp")
    ):
        raise RuntimeError("遥测接收进程与所登记隧道之间尚无连接。")
    masters = [
        p
        for p in owner.children()
        if p.name() == "ssh"
        and pinned_ssh(p, settings)
        and any(
            c.status == "LISTEN" and c.laddr == address for c in p.connections("tcp")
        )
    ]
    if len(masters) != 1:
        raise RuntimeError("本场端口必须属于同一采集进程启动并验证的 SSH 主连接。")
    with ExitStack() as stack:
        monitor = select.poll()
        descriptors = {}
        for p in (owner, writer, masters[0]):
            fd = os.pidfd_open(p.pid)
            stack.callback(os.close, fd)
            monitor.register(fd, select.POLLIN)
            descriptors[p.pid] = fd
            if not p.is_running():
                raise RuntimeError("核验期间采集进程已退出。")

        def check_alive(*, require_recorder=True):
            events = monitor.poll(0)
            if any(
                fd == descriptors[masters[0].pid] or require_recorder
                for fd, _ in events
            ):
                raise RuntimeError("本场原采集进程或 SSH 隧道已关闭；请重新核验。")

        check_alive()
        yield endpoint, check_alive


def decode_imu_heading(payload):
    """Return (board timestamp ns, yaw rad, body gyro-z rad/s) from a P30W IMU packet."""
    from latentos.codec import ImuData

    raw = io.BytesIO(payload)
    try:
        msg = ImuData.decode(raw)
    except struct.error as exc:
        raise ValueError("IMU 数据包截断") from exc
    stamp = msg.send_time_ns
    a, g, q = msg.acceleration, msg.angular_velocity, msg.quaternion
    if (
        raw.read(1)
        or stamp <= 0
        or any(
            x.schema_version != x.SCHEMA_VERSION or x.send_time_ns != stamp
            for x in (msg, a, g, q)
        )
    ):
        raise ValueError("IMU 长度、版本或分量时间不符")
    if not all(map(math.isfinite, (a.x, a.y, a.z, g.x, g.y, g.z, q.x, q.y, q.z, q.w))):
        raise ValueError("IMU 含非有限值")
    if abs(math.hypot(q.x, q.y, q.z, q.w) - 1) > 0.02:
        raise ValueError("IMU 四元数偏离单位长度")
    # The common q-norm² divisor cancels in atan2. Both q and -q give the same heading.
    forward_x = q.w * q.w + q.x * q.x - q.y * q.y - q.z * q.z
    forward_y = 2 * (q.w * q.z + q.x * q.y)
    if math.hypot(forward_x, forward_y) < 0.1:
        raise ValueError("机身前轴接近竖直，水平航向不可用")
    return stamp, math.atan2(forward_y, forward_x), g.z


def _imu_clock_reference(session):
    """Anchor board time to a recent complete IMU row from the separate pinned recorder."""
    paths = sorted((Path(session) / "raw").glob("[0-9]*.jsonl.gz*"))
    for path in reversed(paths[-3:]):
        # The active gzip writer can rename its shard while we open it. Reading
        # complete lines also works before its gzip trailer has been flushed.
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            continue
        decoder = zlib.decompressobj(31)
        tail = b""
        with stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                tail = (tail + decoder.decompress(chunk))[-65536:]
        for row in reversed(tail.split(b"\n")[:-1]):
            if not row.startswith(b"[") or b'"latentos/imu"' not in row[:128]:
                continue
            _, host, topic, wire = json.loads(row)
            if (
                topic != IMU
                or type(host) is not int
                or not 0 <= time.monotonic_ns() - host < 2_000_000_000
            ):
                continue
            board, _, _ = decode_imu_heading(bytes.fromhex(wire))
            return host, board
    raise RuntimeError("缺少当前场次新鲜的已记录 IMU，无法核对板端时钟")


class _Controller:
    def __init__(self, client, options_type, check_alive, *, record_turn_arbiter=False):
        self.client = client
        self.options_type = options_type
        self.check_alive = check_alive
        self._reading = None
        self._last_board = 0
        self._turn_arbiter = deque() if record_turn_arbiter else None
        self._turn_arbiter_error = None
        self._lock = threading.Lock()
        self._verified_group = False
        self._imu_reference = None
        self._imu_reading = None
        self._last_imu_board = 0
        # At 200 Hz this covers the 500 ms ending at a control tick, even if
        # newer callbacks arrive before the tick asks for its exact endpoint.
        self._turn_imu_history = deque(maxlen=256)

    def imu(self, sample):
        with self._lock:
            self._imu_reading = None
            host = time.monotonic_ns()
            if self._imu_reference is None:
                return
            try:
                board, yaw, gyro = decode_imu_heading(bytes(sample.payload))
            except (TypeError, ValueError):
                self._turn_imu_history.clear()
                return
            anchor_host, anchor_board = self._imu_reference
            if board <= max(anchor_board, self._last_imu_board):
                self._turn_imu_history.clear()
                return
            # Compare elapsed times. The board and workstation wall clocks have
            # independent offsets; subtracting their Unix timestamps is invalid.
            if abs((host - anchor_host) - (board - anchor_board)) > IMU_FRESH_NS:
                self._turn_imu_history.clear()
                return
            self._last_imu_board = board
            self._imu_reading = (host, board, yaw, gyro)
            self._turn_imu_history.append(self._imu_reading)

    def latest_imu(self):
        self.check_alive()
        with self._lock:
            if (
                self._imu_reading is None
                or not 0 <= time.monotonic_ns() - self._imu_reading[0] <= IMU_FRESH_NS
            ):
                return None
            return self._imu_reading

    def turn_imu_window(self, end_board_ns):
        """Every raw callback through this exact tick, including the 500 ms boundary bracket."""
        self.check_alive()
        with self._lock:
            rows = []
            for row in reversed(self._turn_imu_history):
                if row[1] <= end_board_ns:
                    rows.append(row)
                    if row[1] <= end_board_ns - TURN_IMU_WINDOW_NS:
                        break
            if (not rows or rows[0][1] != end_board_ns
                    or rows[-1][1] > end_board_ns - TURN_IMU_WINDOW_NS
                    or not 0 <= time.monotonic_ns() - rows[0][0] <= IMU_FRESH_NS):
                return ()
            return tuple(reversed(rows))

    def selected(self, sample):
        stamp = time.monotonic_ns()
        with self._lock:
            self._reading = None
            try:
                raw = io.BytesIO(bytes(sample.payload))
                msg = self.client.velocity_cls.decode(raw)
                values = (msg.x, msg.y, msg.yaw)
                if (
                    not raw.read(1)
                    and msg.schema_version == msg.SCHEMA_VERSION
                    and msg.send_time_ns > self._last_board
                    and all(map(math.isfinite, values))
                ):
                    self._last_board = msg.send_time_ns
                    self._reading = (stamp, *values)
            except (ValueError, TypeError, struct.error):
                pass
            if self._turn_arbiter is not None and self._turn_arbiter_error is None:
                if self._reading is None:
                    self._turn_arbiter_error = "转向期间仲裁帧无效或板端时钟倒退"
                elif len(self._turn_arbiter) >= TURN_ARBITER_CAPACITY:
                    self._turn_arbiter_error = "转向仲裁队列溢出，无法逐帧验证"
                else:
                    self._turn_arbiter.append(self._reading)

    def turn_arbiter_samples(self):
        """Atomically drain every delivered arbiter callback and return the newest watermark."""
        self.check_alive()
        with self._lock:
            if self._turn_arbiter is None:
                raise RuntimeError("未启用逐帧转向仲裁订阅")
            if self._turn_arbiter_error is not None:
                raise RuntimeError(self._turn_arbiter_error)
            rows = list(self._turn_arbiter)
            self._turn_arbiter.clear()
            return rows, self._reading

    def latest(self):
        self.check_alive()
        with self._lock:
            return self._reading

    def check_locomotion(self):
        self._verified_group = False
        self.check_alive()
        req = self.options_type(timeout_ms=800, request_id=uuid.uuid4().hex)
        state = self.client.query_motion_control_state(req)
        if (
            not state.ok
            or state.request_id != req.request_id
            or state.is_transitioning
            or state.current_group != "locomotion"
        ):
            raise RuntimeError(
                f"控制器尚未确认稳定 locomotion 模式，当前组 {state.current_group!r}。"
            )
        self.check_alive()
        self._verified_group = True

    def send(self, x, y, yaw):
        moving = any((x, y, yaw))
        if not all(map(math.isfinite, (x, y, yaw))) or (
            moving and not self._verified_group
        ):
            raise RuntimeError(
                "非零运动指令前须确认 locomotion 模式，且所有分量必须有限。"
            )
        self.check_alive(require_recorder=moving)
        if self.client.session.is_closed() or not list(
            self.client.session.info.transports()
        ):
            raise RuntimeError("原 SDK 传输已断开，无法提交指令。")
        return self.client.send_velocity(x, y, yaw)


@contextmanager
def open_controller(session, *, with_imu=False, with_arbiter=False):
    with verified_endpoint(session) as (endpoint, check_alive), ExitStack() as cleanup:
        Client, QueryOptions = load_vendor()
        config = {
            "mode": "client",
            "connect": {
                "endpoints": ["tcp/" + endpoint],
                "timeout_ms": 1200,
                "exit_on_failure": True,
            },
            "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
            "transport": {"shared_memory": {"enabled": False}},
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json5") as f:
            json.dump(config, f)
            f.flush()
            check_alive()
            client = Client(client_config_path=f.name)
        cleanup.callback(client.close)
        if client.velocity_candidate_topic != CANDIDATE:
            raise RuntimeError("SDK 指令发布地址与 P30W 原厂仲裁候选话题不符。")
        controller = _Controller(client, QueryOptions, check_alive,
                                 record_turn_arbiter=with_imu or with_arbiter)
        sub = client.session.declare_subscriber(SELECTED, controller.selected)
        cleanup.callback(sub.undeclare)
        if with_imu:
            controller._imu_reference = _imu_clock_reference(session)
            imu_sub = client.session.declare_subscriber(IMU, controller.imu)
            cleanup.callback(imu_sub.undeclare)
        check_alive()
        yield controller
