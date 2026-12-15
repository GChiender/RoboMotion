"""Store the board's native camera packets alongside one live P30W recording."""
import concurrent.futures, json, os, select, shutil, signal, struct, subprocess, sys, threading, time
from pathlib import Path
out=Path(__file__).resolve().parent.parent
session=out.parent
control=Path(sys.argv[1])
os.umask(0o077)
stop=threading.Event()
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
script=(out/'程序/board_uvc.py').read_bytes()
ssh=['ssh','-F','/dev/null','-T','-S',str(control),'-o','BatchMode=yes','-o','ProxyCommand=false','--',sys.argv[2]]
nodes={'video0':'/1-1.3/','video2':'/1-1.4/'}
def read_exact(fd,n):
    result=bytearray(); deadline=time.monotonic()+8
    while len(result)<n:
        if stop.is_set():raise InterruptedError('session stopped')
        if time.monotonic()>deadline:raise TimeoutError('stream timed out')
        if select.select([fd],[],[],.5)[0]:
            block=os.read(fd.fileno(),min(262144,n-len(result)))
            if not block:raise EOFError('ssh eof')
            result.extend(block)
    return bytes(result)
def run(node,port):
    folder=out/node;folder.mkdir(exist_ok=True)
    seq=max((int(p.stem) for p in folder.glob('[0-9]*') if p.suffix in ('.mjpg','.jsonl') and p.stem.isdigit()),default=0)
    logpath=folder/'events.jsonl'
    epoch=max((json.loads(line)['epoch'] for line in logpath.read_text().splitlines()),default=0) if logpath.exists() else 0
    video=index=None
    with (folder/'events.jsonl').open('a',buffering=1) as journal, (folder/'ssh.log').open('ab',buffering=0) as logs:
        def event(kind,**fields):
            print(json.dumps(dict(event=kind,host_mono_ns=time.monotonic_ns(),epoch=epoch,**fields)),file=journal)
        while not stop.is_set():
            if not control.is_socket():
                stop.wait(.5); continue
            epoch+=1;last_seq=None
            proc=subprocess.Popen(ssh+['exec python3 -u - '+node+' '+port],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs,bufsize=0)
            try:
                proc.stdin.write(script);proc.stdin.close()
                while not stop.is_set():
                    hlen,n=struct.unpack('>II',read_exact(proc.stdout,8))
                    if not 0<hlen<=4096 or n>8*1024*1024:raise ValueError('invalid packet header')
                    meta=json.loads(read_exact(proc.stdout,hlen))
                    data=read_exact(proc.stdout,n)
                    mono=time.monotonic_ns();wall=time.time_ns()
                    if meta.pop('type')=='format':
                        event('format',**meta);continue
                    if last_seq is not None and meta['sequence']!=(last_seq+1)&0xffffffff:
                        event('sequence_gap',previous=last_seq,current=meta['sequence'])
                    last_seq=meta['sequence']
                    jpg=data.startswith(b'\xff\xd8') and data.rfind(b'\xff\xd9')>=2
                    if not jpg or meta['v4l2_flags']&0x40:event('frame_flagged',sequence=last_seq,jpeg_markers=jpg)
                    if video is None or mono-segment_begin>=60_000_000_000 or video.tell()+n>256*1024**2:
                        if video is not None:video.close();index.close()
                        seq+=1;base=folder/f'{seq:07d}';segment_begin=mono
                        video=base.with_suffix('.mjpg').open('xb')
                        index=base.with_suffix('.jsonl').open('x',buffering=1)
                    offset=video.tell()
                    video.write(data);video.flush()
                    meta.update(host_rx_mono_ns=mono,host_rx_unix_ns=wall,offset_bytes=offset,
                                length_bytes=len(data),epoch=epoch,jpeg_markers=jpg)
                    print(json.dumps(meta,separators=(',',':')),file=index)
            except (EOFError,BrokenPipeError,TimeoutError,InterruptedError) as exc:
                event('stream_end',reason=str(exc))
            finally:
                if video is not None:video.close();index.close();video=index=None
                if proc.poll() is None:proc.terminate()
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdout.close()
            stop.wait(.75)
        event('recording_stopped')
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    tasks=[pool.submit(run,n,p) for n,p in nodes.items()]
    try:
        while not stop.wait(.5):
            if any(t.done() for t in tasks): break
            state=json.loads((session/'capture.json').read_text())
            if state['state']!='recording' or time.monotonic_ns()-state['updated_mono_ns']>30_000_000_000:break
            if shutil.disk_usage(out).free<2*1024**3:break
    finally:
        stop.set()
        for t in tasks:t.result()
