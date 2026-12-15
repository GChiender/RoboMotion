"""Retrospective regional overlap on AC sign sets. Never claims freshness."""
from pathlib import Path
import json
import sys
import os
import numpy as np
import cv2

from .still_cases import (TEST,src,still,records,workers,observe,classify,joined,
                          feature,transform,freeze,MODES)
NEW=('half','gamma')


def counts(x):
    return x.reshape(5,9,5,16,10).sum((1,3,4))


def novelty(a,b):
    capacity=np.minimum(counts(a!=0),counts(b!=0))
    common=counts(a*b>0)
    good=capacity>=64
    if good.sum()<15:
        return None
    return float(np.median(1-common[good]/capacity[good]))


def raw(part):
    a=still.extract(src.decode(src.packet(part[0]),False))
    rows=[]
    for r in part[1:]:
        b=still.extract(src.decode(src.packet(r),False))
        rows.append(dict(camera=r['camera'],seq=r['seq'],value=novelty(a,b)))
        a=b
    return rows


def simulate(job):
    block,thresholds,limits=job
    anchor=block[0]
    images=[src.decode(src.packet(r),False) for r in block]
    original=still.extract(images[0])
    ch=anchor['camera']
    seed0=2026121200+100000*src.CAMS.index(ch)+anchor['seq']
    top,left=np.random.default_rng(seed0).integers([0,0],[361,641])
    band={r['band'] for r in block[1:]}
    group=next(iter(band)) if len(band)==1 else 'mixed'
    results=[]
    for method in MODES+NEW:
        seed=seed0+(777777 if method in NEW else 0)
        for kind in ('fresh','frozen'):
            last=anchor
            a=original
            for i,r in enumerate(block[1:]):
                x=images[i+1]
                frame=x
                rng=np.random.default_rng(seed+i+1)
                if kind=='frozen':
                    frame=images[0].copy()
                    if method=='partial':
                        frame[540:]=x[540:]
                    elif method=='panel':
                        frame[top:top+360,left:left+640]=x[top:top+360,left:left+640]
                    elif method=='half':
                        k=int(rng.integers(0,641))
                        frame[:,k:k+640]=x[:,k:k+640]
                if method=='gamma':
                    power=np.random.default_rng(seed+i+250).uniform(.72,1.4)
                    frame=cv2.LUT(frame,(255*(np.arange(256)/255)**power).round().astype(np.uint8))
                b,digest,quality=transform(frame,method,i,seed+i+1)
                s=observe(r,last,a,b,digest)
                s['check']=classify(s,thresholds)
                s['extent']=feature(a,b)
                s['joined']=joined(s,limits)
                s.update(first=block[1]['seq'],group=group,method=method,kind=kind,quality=quality,
                         seed=seed+i+1,from_first_ms=(r['host']-block[1]['host'])/still.MS,
                         last_good_age_ms=(r['host']-anchor['stamp'])/still.MS if kind=='frozen' else None,
                         value=novelty(a,b))
                results.append(s)
                a=b
                last=dict(r,raw=digest)
    return results


def extend(out):
    plan=freeze(out)
    plan.update(extra={p.name:src.digest(p) for p in [Path(__file__),TEST/'novelty.md',out/'成对干预.csv']},
                new=list(NEW))
    return plan


def apply(r,thresholds):
    r['region']=still.signal(r['value'],thresholds[r['camera']],int(r['dt']),int(r['dh']),
                             int(r['host'])-int(r['stamp']))


def main(out,batch):
    plan=extend(out)
    if batch=='D1':
        src.dump(out/'新增登记.json',plan)
    else:
        src.need(plan==json.loads((out/'新增登记.json').read_text()),'changed')
    stride=int(os.getenv('P30_STILL_STRIDE','83'))
    frames=records(batch)
    jobs=[]
    windows=[]
    base=json.loads((out/'阈值.json').read_text())
    local=json.loads((out/'空间阈值.json').read_text())
    for ch in src.CAMS:
        block=[r for r in frames if r['camera']==ch]
        jobs.extend(block[i:i+stride+1] for i in range(0,len(block)-1,stride))
        if batch=='D2':
            windows.extend((part,base,local) for kind,part in src.cases(block) if kind=='fixed')
    with workers() as pool:
        scores=[s for part in pool.map(raw,jobs) for s in part]
    refs=src.read(out/(batch+'原片空间.csv'))
    for r,s in zip(refs,scores,strict=True):
        src.need(r['camera']==s['camera'] and int(r['seq'])==s['seq'],'raw binding')
        r['value']=s['value']
    if batch=='D1':
        thresholds={ch:still.fit([r['value'] for r in refs if r['camera']==ch and r['band']=='still' and r['support']=='ok'])
                    for ch in src.CAMS}
        src.dump(out/'新增阈值.json',thresholds)
    else:
        thresholds=json.loads((out/'新增阈值.json').read_text())
    print(batch,thresholds,flush=True)
    for r in refs:
        apply(r,thresholds)
    src.write(out/(batch+'原片新增.csv'),refs)
    if batch=='D1':
        return
    with workers() as pool:
        full=[r for sub in pool.map(simulate,windows) for r in sub]
    for r in full:
        apply(r,thresholds)
    old=[r for r in full if r['method'] in MODES]
    for r,s in zip(src.read(out/'成对干预.csv'),old,strict=True):
        src.need(all(r[k]==('' if s[k] is None else str(s[k])) for k in r),'matrix prefix')
    print(len(old),len(full),flush=True)
    src.write(out/'新增复算.csv',full)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
