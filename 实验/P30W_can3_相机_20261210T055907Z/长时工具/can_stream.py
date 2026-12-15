#!/usr/bin/env python3
"""本机只读记录 P30W 的 can2、can3。秒数为 0 时，按 Ctrl+C 收尾。"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import time

REMOTE = "exec candump -d -L -T 3000 'can2,0:0,#1FFFFFFF' 'can3,0:0,#1FFFFFFF'"
FRAME = re.compile(rb'\(\d+\.\d+\)\s+can([23])\s+([0-9A-Fa-f]{3,8})#(?:R[0-8]?|(?:#[0-9A-Fa-f])?(?:[0-9A-Fa-f]{2}){0,64})\r?\n')


def record(args):
    out = args.output
    started = time.monotonic()
    deadline = started + args.seconds if args.seconds else math.inf
    stop = None
    counts = {'frames': {'can2': 0, 'can3': 0}, 'error_frames': {'can2': 0, 'can3': 0},
              'segments': 0, 'attempts': 0, 'disconnects': 0}
    ssh = ['ssh', '-F', '/dev/null', '-n', '-T', '-S', str(args.socket.resolve()),
           '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false', 'robot.invalid', REMOTE]

    def request_stop(signum, frame):
        nonlocal stop
        stop = signal.Signals(signum).name

    def running():
        return not stop and time.monotonic() < deadline

    def event(name, **fields):
        print(json.dumps({'host_unix_ns': time.time_ns(), 'event': name, **fields}), file=events, flush=True)

    def chunks(proc):
        last = time.monotonic()
        try:
            while running():
                if not select.select([proc.stdout], [], [], 0.1)[0]:
                    if time.monotonic() - last > 8:
                        event('no_data_timeout')
                        break
                    continue
                block = os.read(proc.stdout.fileno(), 65536)
                if not block:
                    break
                last = time.monotonic()
                yield block
        finally:
            # 只结束自己的复用客户端，不操作 SSH 主会话或远端网口。
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        # SSH 主进程也可能持有管道写端。仅收取已到达的尾部，避免等待主连接退出。
        os.set_blocking(proc.stdout.fileno(), False)
        yield proc.stdout.read(1 << 20) or b''

    def collect(proc):
        pending = b''
        output = None
        segment = 0
        def finish():
            if output is not None:
                output.close()
                part.rename(part.with_suffix(''))
                event('segment_closed', file=part.stem, frames=segment)

        for block in chunks(proc):
            t = time.monotonic()
            lines = (pending + block).split(b'\n')
            pending = lines.pop()
            if len(pending) > 65536:
                warnings.write(pending + b'\n')
                pending = b''
            payload = bytearray()
            for line in lines:
                raw = line + b'\n'
                parsed = FRAME.fullmatch(raw)
                if not parsed:
                    warnings.write(raw)
                    continue
                bus = 'can' + parsed[1].decode()
                counts['frames'][bus] += 1
                if int(parsed[2], 16) & 0x20000000:
                    counts['error_frames'][bus] += 1
                payload.extend(raw)
            if not payload:
                continue
            if output is None or t >= rollover:
                finish()
                counts['segments'] += 1
                part = out / f"can-{counts['segments']:06d}.log.gz.part"
                output = gzip.open(part, 'xb', compresslevel=1)
                rollover = t + args.segment_seconds
                segment = 0
                event('segment_started', file=part.stem)
            output.write(payload)
            segment += payload.count(b'\n')
        if pending:
            warnings.write(b'incomplete: ' + pending + b'\n')
        finish()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with (out/'events.jsonl').open('x') as events, (out/'warnings.log').open('ab', buffering=0) as warnings:
        event('start', seconds=args.seconds, segment_seconds=args.segment_seconds, command=REMOTE)
        while running():
            if not args.socket.is_socket():
                event('waiting_for_master')
                while running() and not args.socket.is_socket():
                    time.sleep(0.1)
                continue
            counts['attempts'] += 1
            event('ssh_attempt', attempt=counts['attempts'])
            with subprocess.Popen(ssh, stdout=subprocess.PIPE, stderr=warnings, start_new_session=True) as proc:
                collect(proc)
            if running():
                counts['disconnects'] += 1
                event('disconnect', returncode=proc.returncode)
                retry = time.monotonic() + 1
                while running() and time.monotonic() < retry:
                    time.sleep(0.1)
        counts.update(stop=stop or 'duration', elapsed_seconds=time.monotonic()-started,
                      warning_bytes=warnings.tell())
        event('stop', **counts)
        (out/'summary.json').write_text(json.dumps(counts, indent=2) + '\n')
    return 0 if sum(counts['frames'].values()) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('socket', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('seconds', type=float)
    parser.add_argument('--segment-seconds', type=float, default=60)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error('采集时长必须为有限非负秒数')
    if not math.isfinite(args.segment_seconds) or args.segment_seconds <= 0:
        parser.error('分段秒数必须为有限正数')
    os.umask(0o077)
    try:
        args.output.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        parser.error('为避免覆盖，请使用新目录')
    return record(args)


if __name__ == '__main__':
    raise SystemExit(main())
