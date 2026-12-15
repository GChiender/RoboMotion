"""Visual only. No telemetry, locomotion labels, pose or visual IMU map as inputs."""
import csv, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from s2r_jointloop.camera_run import batches,offline,f

cv2.setNumThreads(1)


def shift(a,b):
    """Template-matched displacement of central textured regions with 2-D search."""
    hits=[]
    for y in [32,76,120]:
        for x in [94,138,182,226]:
            patch=a[y-16:y+16,x-18:x+18]
            if cv2.meanStdDev(patch)[1][0,0]<6:continue
            roi=b[y-29:y+29,x-80:x+80]
            score=cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
            _,s,_,(u,v)=cv2.minMaxLoc(score)
            if s<.68 or u in (0,124) or v in (0,26):continue
            left,top,right=map(float,score[v,u-1:u+2])
            d=left+right-2*top
            hits.append(u-62+(.5*(left-right)/d if d else 0.))
    if not hits:return 0.,0
    mid=np.median(hits)
    good=[v for v in hits if abs(v-mid)<max(2.,abs(mid)*.25)]
    if not good:return 0.,0
    return float(np.median(good)),len(good)


def cross(x,y,sign):
    if sign*x<=0<sign*y:return -x/(y-x)
    return None


def intervals(dx):
    windows=[]
    for sign in [1,-1]:
        ii=np.flatnonzero(np.asarray(dx)*sign>3)
        for g in np.split(ii,np.flatnonzero(np.diff(ii)>3)+1):
            if len(g)>=16:windows.append((int(g[0]),int(g[-1]),sign))
    return sorted(windows)


def decode(r,mode=cv2.IMREAD_REDUCED_GRAYSCALE_4):
    with (f.SOURCE/'同步影像'/r['camera']/f"{r['segment']:07d}.mjpg").open('rb') as fp:
        fp.seek(r['offset_bytes'])
        im=cv2.imdecode(np.frombuffer(fp.read(r['length_bytes']),np.uint8),mode)
        if im is None:raise ValueError('bad mjpeg')
        return im


def scan(chunk):
    a,b,stream=chunk
    last=decode(stream[a-1]) if a else None
    out=[]
    for r in stream[a:b]:
        im=decode(r)
        dx,n=shift(last,im) if last is not None and not r['faults'] else (0.,0)
        out.append(dict(camera=r['camera'],sequence=r['sequence'],board_ns=r['board_ns'],
                        v4l2_ns=r['v4l2_mono_ns'],fault='|'.join(r['faults']),dx=dx,n=n))
        last=im
    return out


def table(path,rows):
    with path.open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(out):
    pairs,hashes=batches()
    (out/'片源.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2))
    with ThreadPoolExecutor(4) as pool:
        for stream in zip(*pairs):
            rows=sum(pool.map(scan,[(i,i+100,stream) for i in range(0,len(stream),100)]),[])
            table(out/(stream[0]['camera']+'.csv'),rows)
            print(stream[0]['camera'],intervals([r['dx'] if r['n']>=3 else 0. for r in rows]),flush=True)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
