#!/usr/bin/env python3
"""Save two P30W UVC streams over an existing SSH master. Does not log in or send motion commands."""
import argparse
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SEGMENT_NS = 60_000_000_000
MAX_BYTES = 256 * 1024 * 1024
MAX_FRAME = 4 * 1024 * 1024


class Segments:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir()
        self.count = self.frames = 0
        self.video = None

    def close(self):
        if self.video is not None:
            self.video.close()
            self.index.close()
            self.video = None

    def append(self, frame, unix, mono):
        if (self.video is None or mono - self.start >= SEGMENT_NS
                or self.video.tell() + len(frame) > MAX_BYTES):
            self.close()
            self.count += 1
            self.start = mono
            base = self.folder / f'{self.count:07d}'
            self.video = base.with_suffix('.mjpg').open('xb')
            self.index = base.with_suffix('.jsonl').open('x',buffering=1)
        offset = self.video.tell()
        self.video.write(frame)
        self.video.flush()
        self.index.write(f'[{unix},{mono},{offset},{len(frame)}]\n')
        self.frames += 1


def receive(proc, writer, stop):
    buf = bytearray()
    last = time.monotonic()
    while not stop.is_set():
        if not select.select([proc.stdout],[],[],0.2)[0]:
            if time.monotonic()-last > 10:
                return 'frame_timeout'
            continue
        data = os.read(proc.stdout.fileno(),65536)
        unix, mono = time.time_ns(), time.monotonic_ns()
        if not data:
            return 'ssh_eof'
        buf.extend(data)
        while True:
            start = buf.find(b'\xff\xd8')
            if start < 0:
                del buf[:-1]
                break
            if start:
                del buf[:start]
            end = buf.find(b'\xff\xd9',2)
            if end < 0:
                if len(buf) > MAX_FRAME:
                    return 'oversize_frame'
                break
            writer.append(buf[:end+2],unix,mono)
            del buf[:end+2]
            last = time.monotonic()
    return 'stop'


def camera(args, node, stop):
    remote = (f'exec /usr/bin/ffmpeg -nostdin -hide_banner -loglevel error -f v4l2 '
              f'-input_format mjpeg -framerate {args.fps} -video_size 1280x720 '
              f'-i /dev/{node} -an -c:v copy -flush_packets 1 -f mjpeg pipe:1')
    cmd = ['ssh','-T','-S',str(args.socket),'-o','BatchMode=yes','-o','ProxyCommand=false',
           'robot.invalid',remote]
    writer = Segments(args.directory/node)
    attempts = 0
    with (writer.folder/'events.log').open('xb',buffering=0) as log:
        while not stop.is_set():
            if not args.socket.is_socket():
                stop.wait(0.25)
                continue
            attempts += 1
            log.write(f'{time.time_ns()} start {attempts}\n'.encode())
            proc = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                    stderr=log,bufsize=0,start_new_session=True)
            try:
                reason = receive(proc,writer,stop)
            finally:
                proc.stdout.close()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                writer.close()
            log.write(f'{time.time_ns()} {reason} exit={proc.returncode} frames={writer.frames}\n'.encode())
            stop.wait(1)
    return dict(frames=writer.frames,segments=writer.count,attempts=attempts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('socket',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('seconds',type=float,help='0 runs until SIGINT or SIGTERM')
    p.add_argument('--fps',type=int,choices=[5,10,15,30],default=5)
    args = p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0:
        p.error('seconds must be finite and nonnegative')
    os.umask(0o077)
    stop = threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: stop.set())
    args.directory.mkdir(parents=True,exist_ok=False)
    meta = dict(start_unix_ns=time.time_ns(),fps_requested=args.fps,size=[1280,720],
                index=['rx_unix_ns','rx_mono_ns','offset_bytes','length_bytes'],
                time_reference='local host reception of JPEG end marker, not camera exposure')
    (args.directory/'capture.json').write_text(json.dumps(meta,indent=2)+'\n')
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={k:pool.submit(camera,args,k,stop) for k in ('video0','video2')}
        for future in tasks.values():
            future.add_done_callback(lambda f: stop.set() if f.exception() else None)
        try:
            stop.wait(args.seconds or None)
        finally:
            stop.set()
        result={k:f.result() for k,f in tasks.items()}
    result['end_unix_ns']=time.time_ns()
    (args.directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return 0 if all(result[k]['frames'] for k in tasks) else 2


if __name__=='__main__':
    raise SystemExit(main())
