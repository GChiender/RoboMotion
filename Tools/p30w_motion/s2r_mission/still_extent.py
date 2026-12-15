"""Independent raw-stream recomputation with spatial support and separate D1 fit."""
import json
import os
import sys
from pathlib import Path
import numpy as np

from . import still_spatial as sp
from .still_raw import TEST,src,still,records,workers,design,observe,classify


def joined(r,limits):
    if r['check']!='none':
        return r['check']
    if r['extent'] is not None and r['extent']<limits[r['camera']]:
        return 'local'
    return 'none'


def compute(part):
    last=part[0]
    a=still.extract(src.decode(src.packet(last),False))
    out=[]
    for r in part[1:]:
        b=still.extract(src.decode(src.packet(r),False))
        s=observe(r,last,a,b,r['raw'])
        s['extent']=sp.feature(a,b)
        out.append(s)
        last,a=r,b
    return out


def main(out,batch):
    plan=design()
    src.need(json.loads((out/'登记.json').read_text())==plan,'design changed')
    plan['extra']={p.name:src.digest(p) for p in [Path(__file__),Path(sp.__file__),TEST/'spatial.md',out/'阈值.json']}
    if batch=='D1':
        src.dump(out/'补充登记.json',plan)
    else:
        src.need(json.loads((out/'补充登记.json').read_text())==plan,'plan changed')
    frames=records(batch)
    jobs=[]
    stride=int(os.getenv('P30_STILL_STRIDE','251'))
    for ch in src.CAMS:
        block=[x for x in frames if x['camera']==ch]
        jobs.extend(block[i:i+stride+1] for i in range(0,len(block)-1,stride))
    with workers() as pool:
        scores=[r for part in pool.map(compute,jobs) for r in part]
    thresholds=json.loads((out/'阈值.json').read_text())
    for r,b in zip(scores,src.read(out/(batch+'原片.csv')),strict=True):
        r['check']=classify(r,thresholds)
        src.need(all(b[k]==('' if r[k] is None else str(r[k])) for k in b),'prefix')
    if batch=='D1':
        limits={}
        for ch in src.CAMS:
            vals=[r['extent'] for r in scores if r['camera']==ch and r['support']=='ok' and r['band']=='still']
            limits[ch]=sp.limit(vals)
            print(ch,len(vals),np.percentile([v for v in vals if v is not None],[0,1,5,50,95,100]))
        src.dump(out/'空间阈值.json',limits)
    else:
        limits=json.loads((out/'空间阈值.json').read_text())
    for r in scores:
        r['joined']=joined(r,limits)
    src.write(out/(batch+'原片空间.csv'),scores)
    print(limits)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
