"""Compare board-time scores with last valid substep, keeping each wheel paired across alternatives."""
from pathlib import Path
import csv,sys
from collections import defaultdict
import numpy as np
def read(f):
    with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def write(f,items):
    with f.open('x',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)
def rmse(q):return np.sqrt((q*q).mean())
root=Path(sys.argv[1])
pairs=[]
rows=[]
check=0
for folder in (root,root/'角度拆分'):
    for stage in ('开发','复验'):
        dest=folder/stage
        data=defaultdict(list)
        index=read(dest/'轨迹.csv')
        for r in index:
            with np.load(dest/r['file']) as f:
                names=list(f['models'])
                assert (f['cutoff']<f['start'][:,None]).all()
                ok=f['step']>=0
                jitter=f['proxy_ns'][ok]-f['start'][ok]-500000*f['step'][ok]
                assert min(jitter)>=0 and max(jitter)<500000
                for j,name in enumerate(names):
                    e=f['sim'][:,j,1,38:42]-f['truth'][:,0,12:,1]
                    g,a,b=f['proxy'].transpose(1,0,2)
                    mask=(g>.0005)&(g<.015)&(a>=85)&(b>=85)
                    near=f['frame'][:,j,38:42]-f['truth'][:,0,12:,1]
                    data[r['source'],name].append((e,near,mask,f['aux'][:,0,:,0],f['aux'][:,j,:,0],ok))
        for r in read(dest/'指标.csv'):
            key=r['source'],r['model']
            name=r['model']
            e,v,mask,f,g,ok=map(np.concatenate,zip(*data[key]))
            assert mask.sum()==int(r['count'])
            assert abs(rmse(e)-float(r['all20']))<1e-13
            assert abs(rmse(e[mask])-float(r['near20']))<1e-13
            check+=2
            if name in ('fit1','mount','r2p1'):
                rows.append(dict(source=key[0],model=name,valid=ok.sum(),board=rmse(e[ok]),aligned=rmse(v[ok]),
                                 board_high=rmse(e[mask]),aligned_high=rmse(v[mask])))
            if name not in ('mount','r2p1'):continue
            baseline=np.concatenate([u[0]for u in data[key[0],names[0]]])
            for first in [False,True]:
                for last in [False,True]:
                    pick=mask&((f>=35.)==first)&((g>=35.)==last)
                    if not np.any(pick):continue
                    q=baseline[pick]
                    p=e[pick]
                    pairs.append(dict(source=key[0],model=name,first=int(first),last=int(last),count=pick.sum(),
                                     old=rmse(q),new=rmse(p),gain_sse=np.sum(q**2-p**2)))
print(check,'checks')
write(root/'支持变化.csv',pairs)
write(root/'时标敏感度.csv',rows)
