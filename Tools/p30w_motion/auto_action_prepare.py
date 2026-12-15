"""补齐已启动的 P30W 父场只读采集。运行于 Ubuntu 用户会话。"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import closing
import psutil

from auto_action_sdk import lock_owner, verified_endpoint

TEMPLATE = Path(__file__).resolve().with_name("auto_capture_templates")
IMAGES = Path("同步影像")
GATE = Path("三路严格稳定监测")
INDEX = IMAGES / "时间对齐"
REC = IMAGES / "程序/record_uvc.py"
BOARD_CAMERA = IMAGES / "程序/board_uvc.py"
PAIR = INDEX / "pair_frames.py"
BOARD_PAIR = INDEX / "board_time.py"
MONITOR = GATE / "monitor.py"
STAMP = "只读采集准备.json"
HASHES = {
    REC: "fe9e19468ee02e7b012bd34f3d33d4aedfcaa1a075c181203d3f41dc26e8c289",
    BOARD_CAMERA: "471680610e0d84e760b94104c247c7fb48dcec9cbeb7a8e41098baffb189c1b3",
    PAIR: "d36c9c56e9c3ffbddf2619323f01ec1293254421dde7c9048ec67502f3f46a46",
    BOARD_PAIR: "6fa900e49b3234fbeb55df5edbc5a0558b03a0f4445aea6e64704c03236cd29a",
    MONITOR: "b8ad936f883984ae09dcf913f24a9bf8992deb393b6dd48b079126e6f9dc15b6",
}


def template_files():
    files = {}
    for rel, digest in HASHES.items():
        data = (TEMPLATE / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"本机已验证的采集脚本 SHA-256 不符：{rel}")
        files[rel] = data
    return files


def owner_record(session, files):
    info = json.loads((session / "session.json").read_text())
    return dict(
        version=1,
        session=str(session),
        capture_id=info["capture_id"],
        boot_id=info["boot_id"],
        script_sha256={str(k): hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )


def owned_inputs(session, files):
    stamp = session / STAMP
    if stamp.is_symlink():
        raise RuntimeError("场次准备记录是符号链接")
    if not stamp.exists():
        return False
    if json.loads(stamp.read_text()) != owner_record(session, files):
        raise RuntimeError("已有准备记录的场次、启动标识或脚本摘要与本次不符")
    for folder in (session / IMAGES, session / GATE):
        if folder.is_symlink() or (
            folder.is_dir() and any(p.is_symlink() for p in folder.rglob("*"))
        ):
            raise RuntimeError(f"已有采集目录含符号链接：{folder}")
    for path, data in files.items():
        dest = session / path
        if dest.exists() and (not dest.is_file() or dest.read_bytes() != data):
            raise RuntimeError(f"已有脚本内容与准备记录不符：{path}")
    return True


def write_once(path, data):
    # link(2) publishes only a complete file and cannot replace an existing name.
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def install_files(session, files):
    if not owned_inputs(session, files):
        if any(os.path.lexists(session / k) for k in (IMAGES, GATE)):
            raise RuntimeError("已有采集目录未登记为本程序创建，停止接管")
        write_once(
            session / STAMP,
            (
                json.dumps(owner_record(session, files), ensure_ascii=False) + "\n"
            ).encode(),
        )
    for rel, data in files.items():
        path = session / rel
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not path.exists():
            write_once(path, data)


def commands(session, control, peer):
    def python(path, *args):
        return ["/usr/bin/python3", "-Bu", str(session / path), *args]

    return {
        "camera": python(REC, str(control), peer),
        "strict": python(PAIR, "--follow"),
        "board": python(BOARD_PAIR, "--follow"),
        "gate": python(MONITOR),
    }


def ssh_camera_target(session, endpoint):
    owner = psutil.Process(lock_owner(session / "record.lock"))
    host, port = endpoint.split(":")
    peers = [
        p
        for p in owner.children()
        if p.name() == "ssh"
        and any(
            c.status == "LISTEN" and c.laddr == (host, int(port))
            for c in p.connections("tcp")
        )
    ]
    if len(peers) != 1 or peers[0].uids().effective != os.getuid():
        raise RuntimeError("没有找到本用户持有的本场专用 SSH 主连接")
    p = peers[0]
    args = p.cmdline()
    if "-S" not in args or "-M" not in args:
        raise RuntimeError("SSH 主连接未登记 ControlPath")
    path = Path(args[args.index("-S") + 1])
    s = path.lstat()
    if not stat.S_ISSOCK(s.st_mode) or s.st_uid != os.getuid():
        raise RuntimeError("SSH ControlPath 不是本用户的本地套接字")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as u:
        u.settimeout(1)
        u.connect(str(path))
        pid, uid, _ = struct.unpack(
            "3i", u.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
    if (pid, uid) != (p.pid, os.getuid()):
        raise RuntimeError("ControlPath 与核验过的 SSH 主连接身份不同")
    return path, args[-1]


def camera_users():
    users = []
    for p in psutil.process_iter(["cmdline"]):
        args = p.info.get("cmdline") or []
        if any(Path(arg).name == "record_uvc.py" for arg in args):
            users.append(f"PID {p.pid}")
    return users


def db_has(session, table):
    path = session / INDEX / "逐帧IMU.sqlite3"
    if not path.is_file():
        return False
    try:
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.2)
        ) as con:
            return (
                con.execute(
                    "SELECT 1 FROM sqlite_master WHERE name=?", (table,)
                ).fetchone()
                is not None
            )
    except sqlite3.OperationalError as exc:
        if "locked" in str(exc) or "busy" in str(exc):
            return False
        raise


def running_inputs(session):
    try:
        capture_id = json.loads((session / "session.json").read_text())["capture_id"]
        gate = json.loads((session / GATE / "当前状态.json").read_text())
        match = json.loads((session / INDEX / "实时核对.json").read_text())
        if (
            gate["session_id"] != capture_id
            or not gate["telemetry_fresh"]
            or not 0 <= time.time_ns() - gate["checked_unix_ns"] < 2e9
            or not 0 <= time.time_ns() - match["checked_host_unix_ns"] < 35e9
            or not db_has(session, "frame_imu_board")
        ):
            return False
        for lock in (".index.lock", ".board-index.lock"):
            if not (session / INDEX / lock).exists():
                return False
            try:
                lock_owner(session / INDEX / lock)
            except RuntimeError:
                return False
        for camera in ("video0", "video2"):
            paths = sorted((session / IMAGES / camera).glob("[0-9]*.jsonl"))
            if not paths:
                return False
            # At rollover the current index may be empty while the first frame is written.
            record = None
            for path in reversed(paths[-2:]):
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 16384))
                    rows = [line for line in f if line.endswith(b"\n")]
                if rows:
                    record = json.loads(rows[-1])
                    break
            if (
                not record
                or not record["jpeg_markers"]
                or not record["board_unix_ns"]
                or not 0 <= time.monotonic_ns() - record["host_rx_mono_ns"] < 2e9
                or path.with_suffix(".mjpg").stat().st_size
                < record["offset_bytes"] + record["length_bytes"]
                or not match["cameras"].get(camera, {}).get("counts", {}).get("matched")
            ):
                return False
        return True
    except (OSError, ValueError, KeyError, sqlite3.Error):
        return False


def surviving_helpers(session):
    names = {str(session / k) for k in (REC, PAIR, BOARD_PAIR, MONITOR)}
    busy = [
        p.pid
        for p in psutil.process_iter(["cmdline"])
        if names.intersection(p.info.get("cmdline") or [])
    ]
    for name in (".index.lock", ".board-index.lock"):
        path = session / INDEX / name
        if path.exists():
            try:
                busy.append(lock_owner(path))
            except RuntimeError:
                pass
    return busy


def running_supervisor(session):
    tail = [str(Path(__file__).resolve()), "--supervise", str(session)]
    return any(
        (p.info.get("cmdline") or [])[-3:] == tail
        for p in psutil.process_iter(["cmdline"])
    )


def writable_new_scene(session, files):
    owned = owned_inputs(session, files)
    if not owned and any(os.path.lexists(session / k) for k in (IMAGES, GATE)):
        raise RuntimeError(
            "本场已有影像或门限目录但未登记为本入口创建，请检查既有进程与日志。"
        )
    others = camera_users()
    if others:
        raise RuntimeError("检测到其他双路录像进程：" + ", ".join(others))
    if owned and surviving_helpers(session):
        raise RuntimeError(
            "原场部分采集子进程仍在运行，保留现有原件，请核对服务状态后重试。"
        )
    if not any((p / "Tools/p30w_motion/prepare.py").is_file() for p in session.parents):
        raise RuntimeError(
            "请在工作站 RoboDog 工程下建立采集场次，数据解码需要同工程 prepare.py。"
        )


def live_capture(session, max_age_s):
    state = json.loads((session / "capture.json").read_text())
    return (
        state["state"] == "recording"
        and state["ready"]
        and state["transport_up"]
        and 0 <= time.monotonic_ns() - state["updated_mono_ns"] < max_age_s * 1e9
    )


def supervise(session, *, runtime=None):
    runtime = Path(f"/run/user/{os.getuid()}") if runtime is None else runtime
    with (
        (runtime / "p30w-auto-capture.lock").open("a") as lock,
        verified_endpoint(session) as (endpoint, alive),
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        templates = template_files()
        writable_new_scene(session, templates)
        if not live_capture(session, 3):
            raise RuntimeError("父场三路遥测尚未在线")
        control, peer = ssh_camera_target(session, endpoint)
        alive()
        install_files(session, templates)
        args = commands(session, control, peer)
        children = {}
        try:
            for key in ("strict", "camera", "gate"):
                children[key] = subprocess.Popen(args[key])
            started = time.monotonic()
            while True:
                state = json.loads((session / "capture.json").read_text())
                if state["state"] != "recording":
                    break
                alive()
                if time.monotonic_ns() - state["updated_mono_ns"] > 30e9:
                    raise RuntimeError("父场采集心跳失效")
                for key, worker in children.items():
                    if worker.poll() is not None:
                        raise RuntimeError(
                            f"采集子进程 {key} 已退出，状态码 {worker.returncode}"
                        )
                if "board" not in children:
                    if db_has(session, "frame_imu"):
                        children["board"] = subprocess.Popen(args["board"])
                    elif time.monotonic() - started > 30:
                        raise RuntimeError("逐帧索引建库超时")
                time.sleep(0.5)
        finally:
            for worker in children.values():
                if worker.poll() is None:
                    worker.terminate()
            for worker in children.values():
                try:
                    worker.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
        # Normal parent closure: finish indexes after the last camera frame/telemetry shard.
        for key in ("strict", "board"):
            subprocess.run(args[key][:-1], check=True, timeout=120)


def prepare_capture(session: Path):
    session = Path(session).resolve(strict=True)
    capture_id = json.loads((session / "session.json").read_text())["capture_id"]
    if not re.fullmatch(r"[a-f0-9]{32}", capture_id):
        raise ValueError("场次 capture_id 格式异常")
    with verified_endpoint(session) as (_, alive):
        if not live_capture(session, 3):
            raise RuntimeError("父场需要当前真实的三路遥测与活动的 SSH 采集进程")
        if running_inputs(session):
            return dict(
                status="already_recording", session=str(session), capture_id=capture_id
            )
        unit = f"p30w-capture-inputs-{capture_id}.service"
        attached = running_supervisor(session)
        if not attached:
            templates = template_files()
            writable_new_scene(session, templates)
            command = [
                "systemd-run",
                "--user",
                "--collect",
                "--unit=" + unit,
                "--setenv=OPENBLAS_NUM_THREADS=1",
                "/usr/bin/python3",
                "-Bu",
                str(Path(__file__).resolve()),
                "--supervise",
                str(session),
            ]
            alive()
            subprocess.run(command, check=True)
        # Match files can arrive only after the normal 20-second source shard has closed.
        expires = time.monotonic() + 75
        while time.monotonic() < expires:
            if running_inputs(session):
                return dict(
                    status="recording",
                    session=str(session),
                    capture_id=capture_id,
                    unit=unit,
                )
            alive()
            if subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", unit]
            ).returncode:
                raise RuntimeError(f"采集服务已退出，查看 journalctl --user -u {unit}")
            time.sleep(0.75)
        if not attached:
            subprocess.run(["systemctl", "--user", "stop", unit], check=True)
        raise RuntimeError(
            f"75 秒内未核实双路匹配和遥测；可用原目录重试，查看 journalctl --user -u {unit}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("session", type=Path)
    options = parser.parse_args()
    try:
        if options.supervise:
            supervise(options.session.resolve(strict=True))
        else:
            print(json.dumps(prepare_capture(options.session), ensure_ascii=False))
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
