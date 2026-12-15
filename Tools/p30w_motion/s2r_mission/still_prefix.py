"""Reconstruct each perturbed detector input without any later material or event label."""
from pathlib import Path
import json
import sys
import time
import cv2
import numpy as np
from .still_novelty import (simulate,apply,extend,src,still,workers,records,observe,classify,
                            novelty,feature,joined)


def suffixes(job):
    part,base,local,reg=job
    out=[]
    for i in range(1,len(part)):
        for s in simulate((part[:i+1],base,local)):
            if s['seq']==part[i]['seq']:
                apply(s,reg)
                out.append(s)
    return out


def prefix(out):
    src.need(extend(out)==json.loads((out/'新增登记.json').read_text()),'inputs')
    data=records('D2')
    base,local,reg=[json.loads((out/(p+'阈值.json')).read_text()) for p in ('','空间','新增')]
    expected=src.read(out/'新增复算.csv')
    keys=('camera','seq','method','kind')
    def key(r):
        return tuple(str(r[k]) for k in keys)
    lookup={key(r):r for r in expected}
    src.need(len(lookup)==len(expected)==19800,'unique')
    jobs=[]
    for ch in src.CAMS:
        block=[r for r in data if r['camera']==ch]
        jobs.extend((part,base,local,reg) for kind,part in src.cases(block) if kind=='fixed')
    checks=[]
    with workers() as pool:
        for group in pool.map(suffixes,jobs):
            for s in group:
                ref=lookup.pop(key(s))
                src.need(all(k=='group' or v==('' if s[k] is None else str(s[k])) for k,v in ref.items()),
                         'different after truncation')
                checks.append(dict(camera=s['camera'],seq=s['seq'],method=s['method'],kind=s['kind'],
                                   received=s['host'],prefix_frames=s['seq']-s['first']+2,matched=1))
    src.need(not lookup,'missing')
    src.write(out/'前缀复核.csv',checks)
    print('prefix checks',len(checks),flush=True)


def benchmark(out):
    cv2.setNumThreads(1)
    data=records('D2')
    base,local,reg=[json.loads((out/(p+'阈值.json')).read_text()) for p in ('','空间','新增')]
    original=src.read(out/'D2原片新增.csv')
    known={(r['camera'],int(r['seq'])):r for r in original}
    rows=[]
    for ch in src.CAMS:
        block=[r for r in data if r['camera']==ch]
        last=block[0]
        a=still.extract(src.decode(src.packet(last),False))
        for r in block[1:]:
            z=src.packet(r)
            started=time.perf_counter_ns()
            b=still.extract(src.decode(z,False))
            s=observe(r,last,a,b,src.sha(z))
            s['check']=classify(s,base)
            main=time.perf_counter_ns()
            s['extent']=feature(a,b)
            s['joined']=joined(s,local)
            s['value']=novelty(a,b)
            apply(s,reg)
            done=time.perf_counter_ns()
            ref=known[ch,r['seq']]
            src.need(all(ref[k]==('' if v is None else str(v)) for k,v in s.items()),'stream prefix')
            rows.append(dict(camera=ch,seq=s['seq'],elapsed_ms=(main-started)/still.MS,
                             with_candidates_ms=(done-started)/still.MS,matched=1))
            a=b
            last=r
    src.write(out/'本地计算耗时.csv',rows)
    for name in ('elapsed_ms','with_candidates_ms'):
        print(name,np.percentile([r[name] for r in rows],[50,95,99,100]))


if __name__=='__main__':
    p=Path(sys.argv[1])
    prefix(p)
    benchmark(p)
