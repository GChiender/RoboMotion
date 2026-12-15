"""Pinned OpenSSH local forwarding to the Ethernet-connected P30W."""

import getpass
import ipaddress
import json
from pathlib import Path
import re
import socket
import subprocess
import time

import pexpect


class IdentityError(RuntimeError):
    pass


def validate_settings(cfg):
    hosts = cfg.get("hosts")
    if not isinstance(hosts, list) or not hosts:
        raise ValueError("请配置至少一个已知主板 IP")
    for host in hosts:
        ipaddress.ip_address(host)
    for key in ("interface", "user", "host_key_alias", "device_name"):
        if not re.fullmatch(r"[\w.:%-]+", cfg.get(key, "")) or cfg[key].startswith("-"):
            raise ValueError(f"无效站点配置 {key}")
    if not Path(cfg["known_hosts"]).is_file():
        raise ValueError("缺少已核验的 known_hosts 文件")


def route_matches(host, interface):
    addr, _, scope = host.partition("%")
    if scope and scope != interface:
        return False
    args = ["ip", "-j", "route", "get", addr]
    if scope:
        args.extend(["oif", interface])
    route = subprocess.run(args, capture_output=True, text=True, timeout=4)
    return route.returncode == 0 and any(r.get("dev") == interface for r in json.loads(route.stdout))


class Tunnel:
    def __init__(self, cfg, directory):
        validate_settings(cfg)
        self.cfg = cfg
        self.control = Path(directory) / "ctl"
        self.child = None
        self.secret = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.endpoint = f"127.0.0.1:{self.port}"

    def active(self):
        return self.child is not None and self.child.isalive()

    def close(self):
        if self.child is not None:
            self.child.close(force=True)
            self.child = None
        self.control.unlink(missing_ok=True)

    def connect(self, host):
        self.close()
        cfg = self.cfg
        destination = cfg["user"] + "@" + host
        options = [
            "UserKnownHostsFile=" + cfg["known_hosts"],
            "GlobalKnownHostsFile=/dev/null",
            "HostKeyAlias=" + cfg["host_key_alias"],
            "StrictHostKeyChecking=yes",
            "UpdateHostKeys=no",
            "HostKeyAlgorithms=ssh-ed25519",
            "NumberOfPasswordPrompts=1",
            "ConnectTimeout=3",
            "ServerAliveInterval=2",
            "ServerAliveCountMax=2",
            "ExitOnForwardFailure=yes",
            "PermitLocalCommand=yes",
            "LocalCommand=echo P30-TUNNEL-READY",
        ]
        args = ["-F", "/dev/null", "-T", "-M", "-N", "-S", str(self.control)]
        for opt in options:
            args += ["-o", opt]
        args += ["--", destination]
        self.child = pexpect.spawn("/usr/bin/ssh", args, encoding="utf-8", echo=False, timeout=9)
        try:
            outcome = self.child.expect(["P30-TUNNEL-READY", "(?i)password:", pexpect.EOF])
            if outcome == 1:
                if self.secret is None:
                    self.secret = getpass.getpass("P30W SSH 密码（仅本次进程使用） ")
                self.child.sendline(self.secret)
                outcome = self.child.expect(["P30-TUNNEL-READY", "(?i)password:", pexpect.EOF])
            if outcome != 0:
                reason = self.child.before.lower()
                if outcome == 1 or any(
                    s in reason
                    for s in (
                        "permission denied",
                        "host key verification failed",
                        "identification has changed",
                        "no ed25519 host key is known",
                    )
                ):
                    raise IdentityError("SSH 认证或主机指纹核验失败")
                self.close()
                return False
            # A failed mux lookup must never open a second transport.
            check = subprocess.run(
                [
                    "ssh",
                    "-F",
                    "/dev/null",
                    "-T",
                    "-S",
                    str(self.control),
                    "-o",
                    "ProxyCommand=false",
                    "-o",
                    "BatchMode=yes",
                    "--",
                    destination,
                    "hostname",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if check.returncode:
                self.close()
                return False
            if check.stdout.strip() != cfg["device_name"]:
                raise IdentityError("主机名与已核验的 P30W 不符")
            forward = subprocess.run(
                [
                    "ssh",
                    "-F",
                    "/dev/null",
                    "-S",
                    str(self.control),
                    "-O",
                    "forward",
                    "-o",
                    "ProxyCommand=false",
                    "-o",
                    "BatchMode=yes",
                    "-L",
                    f"127.0.0.1:{self.port}:127.0.0.1:7447",
                    "--",
                    destination,
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if forward.returncode:
                self.close()
                return False
            return True
        except (pexpect.TIMEOUT, subprocess.TimeoutExpired):
            self.close()
            return False
        except BaseException:
            self.close()
            raise


def record(cfg, session, args, launch, event):
    """Wait for the first verified tunnel, then reconnect on the same local port."""
    import signal
    import tempfile

    with tempfile.TemporaryDirectory(prefix="p30w-motion-") as tmp:
        tunnel = Tunnel(cfg, tmp)
        child = None
        stopping = False
        ever_connected = False
        previous_handlers = {}

        def stop(*_):
            nonlocal stopping
            stopping = True
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGINT)

        try:
            # Keep normal Ctrl+C while the first password is being entered.
            print("正在等待 P30W 有线路由和已登记的主机指纹。", flush=True)
            while not stopping:
                if child is not None and child.poll() is not None:
                    break
                if not tunnel.active():
                    if ever_connected:
                        event("ssh_down")
                        ever_connected = False
                    for host in cfg["hosts"]:
                        if stopping:
                            break
                        if route_matches(host, cfg["interface"]) and tunnel.connect(host):
                            ever_connected = True
                            event("ssh_up")
                            break
                    if not ever_connected:
                        time.sleep(0.5)
                        continue
                if child is None:
                    child = launch(tunnel.endpoint)
                    for sig in (signal.SIGINT, signal.SIGTERM):
                        previous_handlers[sig] = signal.signal(sig, stop)
                time.sleep(0.2)
        finally:
            if child is not None:
                if child.poll() is None:
                    child.send_signal(signal.SIGINT)
                child.wait()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
            tunnel.close()
            tunnel.secret = None
    return child.returncode if child is not None else 2
