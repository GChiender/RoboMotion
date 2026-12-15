"""Additional unedited controls. Different stream epochs cannot form a paired sequence."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
from pathlib import Path
import sys
from .real_run import cv2, emit
import numpy as np
from s2r_frameguard.real import reduce
from s2r_camloop.boot_source import RAW, SETS, read, require
from s2r_frameguard.real_source import Row
from .real import period

PINS={'P':'a2244f72ec50493fd1c5fd9c00897493b5cd25e18e7d2f3c0c8a3551c886fb5a',
      'B':'3eedb8ee8c9841d45b5bab1d13c5447710a26a10f64f5dc90fd919b9fbf1eabb'}


def recordings(k):
    meta,video=sha256(),sha256()
    root=RAW/SETS[k][0]/'同步影像'
    streams=defaultdict(list)
    for cam in ('video2','video0'):
        for f in sorted((root/cam).glob('[0-9]*.jsonl')):
            raw=f.with_suffix('.mjpg')
            require(raw.resolve()==raw,'linked raw')
            with raw.open('rb') as fd:
                digest=file_digest(fd,'sha256').hexdigest()
            video.update(f'{f.stem} {cam} {digest}\n'.encode())
            for r in map(json.loads, read(f,h=meta,root=root).splitlines()):
                require(r['jpeg_markers'],'invalid JPEG markers')
                rows=streams[(cam,r['epoch'],r['boot_id'])]
                rows.append(Row(r['sequence'],r['v4l2_mono_ns'],r['board_unix_ns'],
                                r['host_rx_mono_ns'],raw,r['offset_bytes'],r['length_bytes']))
        read(root/cam/'events.jsonl',h=meta,root=root)
    require(meta.hexdigest()==SETS[k][1] and video.hexdigest()==PINS[k],'source drift')
    return streams


def summarize(rows, digests):
    history=[]
    n=hits=0
    records=[]
    for i,(row,digest) in enumerate(zip(rows,digests,strict=True)):
        if i and (rows[i-1].seq+1!=row.seq or not 0<row.mono-rows[i-1].mono<150_000_000):
            history.clear()
        history=(history+[digest])[-6:]
        loop=period(history)
        n+=int(len(history)==6)
        hits+=int(loop!=0)
        records.append(dict(seq=row.seq,v4l2_mono_ns=row.mono,sha256=digest,period=loop))
    return dict(n=len(rows),windows=n,hits=hits),records


def code(row, size=(480,640)):
    src = cv2.imdecode(np.frombuffer(row.data(), np.uint8), cv2.IMREAD_COLOR)
    if src is None or src.shape[:2] != size:
        raise ValueError("Unexpected camera dimensions")
    return sha256(reduce(src)).hexdigest()


def run(dest):
    dest.mkdir(exist_ok=False,parents=True)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    obs,details=[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k in 'BP':
            for (cam,epoch,boot),rows in recordings(k).items():
                base=dict(run=k,cam=cam,epoch=epoch,boot_sha256=sha256(boot.encode()).hexdigest())
                size = (480,640) if (k,cam,epoch)==("B","video2",1) else (720,1280)
                base.update(width=size[1], height=size[0])
                totals,matches=summarize(rows,pool.map(lambda r: code(r,size),rows))
                print(k,cam,epoch,totals,flush=True)
                obs.append({**base,**totals})
                details.extend({**base,**item} for item in matches)
    emit(dest,'单路复核',obs)
    emit(dest,'单路索引',details)
    (dest/'来源.json').write_text(json.dumps({k:[*SETS[k],v] for k,v in PINS.items()},ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
