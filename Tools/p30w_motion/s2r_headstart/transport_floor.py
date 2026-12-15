"""Additional paired CPU comparison on the slower, independent-UDP-bounded release schedule."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from .transport_bench import inputs,PREV,sha,load,replay,read,save
from .transport_stats import releases,require

TABLE=PREV.parent/'main/到达/逐对.csv'
DIGEST='57c180c79d120c63e5f3f61295be09df8e6975a923c78d47c821ab2f4f4fd8b7'
ORDER='BCCB'

def projected(pairs,h):
    require(sha(TABLE)==DIGEST,'bound reference')
    clocks=[]
    for p,old in zip(h,read(TABLE),strict=True):
        d=pairs[int(p['d_seq'])]
        require(d['seq']==p['d_seq']==old['source'] and old['seq']==p['seq'],'source')
        q=tuple(int(p[k]) for k in ('qr','qf'))
        estimate=tuple(int(p[k]) for k in ('rr','rf'))
        lower=tuple(int(d[k]) if d[k] else None for k in ('rear_lb','front_lb'))
        actual=releases(int(p['old']),q,estimate,lower)
        require(max(actual)==int(old['adjusted']) and (not clocks or max(clocks[-1])<min(actual)),'physical ordering')
        clocks.append(actual)
    return clocks

def correction(cases,clocks):
    return {'U'+name[1:]:[(k,n,tuple(t-min(clocks[g[0][0]]) for t in clocks[k])) for k,n,_ in g]
            for name,g in cases.items() if name.startswith('H')}

def collect(out):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(not cv2.ocl.useOpenCL() and os.sched_getaffinity(0)=={28,29} and not os.getenv('CUDA_VISIBLE_DEVICES'),'CPU only')
    cases,d,h,info,old=inputs()
    adjusted=correction(cases,projected(d,h))
    blobs=load(adjusted,info)
    measures=[]
    with ThreadPoolExecutor(max_workers=2) as workers,ThreadPoolExecutor(max_workers=1) as coordinator:
        warm=next(iter(adjusted.values()))[:4]
        for arm in 'BC':replay(workers,coordinator,warm,blobs,arm,-1,'warm')
        for j,arm in enumerate(ORDER):
            for name,g in adjusted.items():
                measures.extend(replay(workers,coordinator,g,blobs,arm,j,name))
                print(j,arm,name,len(g),flush=True)
    save(out/'边界事件.csv',measures)

if __name__=='__main__':collect(Path(sys.argv[1]))
