"""Matched controls and time-preserving interventions. No modified frame leaves RAM."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

from .still_raw import TEST,OLD,src,still,records,workers,design,observe,classify
from .still_extent import joined
from .still_spatial import feature

MODES=('transcode','partial','gain','panel','crop','jitter','noise','coarse')
FLAGS=('suspicious','local')


def transform(x,method,i,seed):
    rng=np.random.default_rng(seed)
    if method in ('transcode','partial'):
        arr=cv2.convertScaleAbs(x,alpha=1.,beta=(-2,1,-1,2,0)[i])
        quality=src.QUAL[i]
    else:
        if method in ('crop','jitter'):
            dy,dx=(3,2) if method=='crop' else rng.integers(-2,3,2)
            x=cv2.copyMakeBorder(x,4,4,4,4,cv2.BORDER_REFLECT)[4+dy:724+dy,4+dx:1284+dx]
        if method=='noise':
            noise=rng.normal(0,2.4,x.shape).round().astype(np.int16)
            x=cv2.add(x,noise,dtype=cv2.CV_8U)
        lut=np.clip(np.arange(256)*rng.uniform(.92,1.08)+rng.uniform(-7,7),0,255).round().astype(np.uint8)
        arr=cv2.LUT(x,lut)
        quality=int(rng.integers(25,46) if method=='coarse' else rng.integers(59,98))
    ok,jpeg=cv2.imencode('.jpg',arr,[cv2.IMWRITE_JPEG_QUALITY,quality])
    src.need(ok,'jpeg')
    return still.extract(src.decode(jpeg,False)),src.sha(jpeg),quality


def matrix(job):
    block,thresholds,limits=job
    anchor=block[0]
    images=[src.decode(src.packet(r),False) for r in block]
    original=still.extract(images[0])
    ch=anchor['camera']
    seed=2026121200+100000*src.CAMS.index(ch)+anchor['seq']
    top,left=np.random.default_rng(seed).integers([0,0],[361,641])
    band={r['band'] for r in block[1:]}
    group=next(iter(band)) if len(band)==1 else 'mixed'
    results=[]
    for method in MODES:
        for kind in ('fresh','frozen'):
            last=anchor
            a=original
            for i,r in enumerate(block[1:]):
                x=images[i+1]
                if kind=='frozen':
                    frame=images[0].copy()
                    if method=='partial':
                        frame[540:]=x[540:]
                    elif method=='panel':
                        frame[top:top+360,left:left+640]=x[top:top+360,left:left+640]
                else:
                    frame=x
                b,digest,quality=transform(frame,method,i,seed+i+1)
                s=observe(r,last,a,b,digest)
                s['check']=classify(s,thresholds)
                s['extent']=feature(a,b)
                s['joined']=joined(s,limits)
                s.update(first=block[1]['seq'],group=group,method=method,kind=kind,quality=quality,
                         seed=seed+i+1,from_first_ms=(r['host']-block[1]['host'])/still.MS,
                         last_good_age_ms=(r['host']-anchor['stamp'])/still.MS if kind=='frozen' else None)
                results.append(s)
                a=b
                last=dict(r,raw=digest)
    return results


def freeze(out):
    plan=design()
    files=[Path(__file__),TEST/'cases.md',out/'补充登记.json',out/'D1原片空间.csv',out/'阈值.json',out/'空间阈值.json']
    plan.update(events={p.name:src.digest(p) for p in files},matrix=list(MODES))
    return plan


def main(out):
    src.need(freeze(out)==json.loads((out/'干预登记.json').read_text()),'matrix changed')
    thresholds=json.loads((out/'阈值.json').read_text())
    limits=json.loads((out/'空间阈值.json').read_text())
    data=records('D2')
    jobs=[]
    for ch in src.CAMS:
        block=[r for r in data if r['camera']==ch]
        jobs.extend((part,thresholds,limits) for kind,part in src.cases(block) if kind=='fixed')
    with workers() as pool:
        scores=[s for group in pool.map(matrix,jobs) for s in group]
    old={(r['camera'],int(r['seq']),r['mode']):r['injected'] for r in src.read(OLD/'D2/注入过程.csv')
         if r['mode'] in MODES and r['panel']=='fixed'}
    same=[s for s in scores if s['kind']=='frozen' and s['method'] in MODES[:2]]
    src.need(len(same)==len(old)==1980,'reference size')
    for s in same:
        src.need(s['digest']==old[s['camera'],s['seq'],s['method']],'reference injected digest')
    src.write(out/'成对干预.csv',scores)
    print('same',len(same),'total',len(scores))


if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2 and sys.argv[2]=='freeze':
        src.dump(out/'干预登记.json',freeze(out))
    else:
        main(out)
