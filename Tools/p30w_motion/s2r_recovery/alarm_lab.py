"""Compute the existing V6 raw colour consistency sub-test only. Never treat it as a clearance."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
import sys,json,hashlib,csv,gzip
from .alarm_sample import ROOT,read,require,SOURCE
from s2r_rgb.fresh import V
BASE=V.parent

def lab_test(rgb):
    sample=cv2.resize(rgb[540:702,516:764],(28,18),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(sample,cv2.COLOR_RGB2LAB).astype(np.float32)
    delta=lab-np.median(lab[-7:],axis=(0,1))
    light=float(abs(delta[:,:,0]).max())
    colour=float(np.linalg.norm(delta[:,:,1:],axis=2).max())
    return dict(light=light,chroma=colour,uniform=int(light<36 and colour<14))

def inspect(m):
    folder=SOURCE/'同步影像'/m['camera']
    file=folder/('%07d.mjpg'%m['segment'])
    require(not file.is_symlink() and file.resolve().is_relative_to(SOURCE.resolve()),'raw')
    with file.open('rb') as f:
        f.seek(m['offset_bytes']);b=f.read(m['length_bytes'])
    require(hashlib.sha256(b).hexdigest()==m['sha256'],'raw JPEG')
    rgb=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR_RGB)
    require(rgb is not None and rgb.shape==(720,1280,3),'dimension')
    return dict(sha256=m['sha256'],**lab_test(rgb))

def references():
    refs=read(BASE/'eval/labels.jsonl')+read(BASE/'v6/restart_review/labels.jsonl')
    indexes={}
    for r in refs:
        p=SOURCE/'同步影像'/r['camera']/('%07d.jsonl'%r['segment'])
        if p not in indexes:indexes[p]=read(p)
        yield {**indexes[p][r['idx']],**r}

def run(dest):
    cv2.setNumThreads(1)
    raw=[r for pair in read(ROOT/'replay/pairs.jsonl') for r in pair]
    sources=raw+list(references())
    require(len(sources)==12926 and len({r['sha256'] for r in sources})==len(sources),'coverage')
    with ThreadPoolExecutor(max_workers=4) as pool,dest.open('x') as fp:
        out=csv.DictWriter(fp,fieldnames=['sha256','light','chroma','uniform'])
        out.writeheader()
        for i,r in enumerate(pool.map(inspect,sources),1):
            out.writerow(r)
            if i%2000==0:print(i,flush=True)
    print(len(sources),'JPEGs verified',cv2.__version__)
if __name__=='__main__':run(Path(sys.argv[1]))
