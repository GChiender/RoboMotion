"""Conditional sensitivity at the two clock-rate assumptions. No clock correction is exported."""
from pathlib import Path
import sys
import numpy as np
from s2r_camloop.audit import overruns,sha,require,csvrows
from s2r_camloop.report import save
from .window import original,profile
from .stages import HERE,MS

def adjust(x,d):
    if d.shape!=x.shape or x.ndim!=1 or np.any(d<0) or np.any(np.diff(x)<=0):
        raise ValueError('invalid delivery')
    idx=np.arange(len(x))
    return np.maximum.accumulate(x+d-idx)+idx

def sweep():
    f=HERE.parent/'link/正式/D全段界.csv'
    require(sha(f)=='693fee3917c5101dd916babf49fc3a0a8a59b1936bbbde4dd9f65009353b06db','link input')
    rows=list(csvrows(f))[7:]
    def col(k):return np.array([int(a[k]) for a in rows])
    p,svc=original()
    tail=p[:,4]-svc-p[:,3]
    require(np.array_equal(col('seq'),p[:,0]) and np.array_equal(col('board_ns'),p[:,3]-p[:,1])
        and np.array_equal(col('prior_tail_ns'),tail+p[:,5]),'origin or uncertainty changed')
    out=[]
    for kind in ('original','pair','history','stress'):
        deficit=np.zeros_like(tail) if kind=='original' else np.maximum(0,col(kind+'_tail_ns')-tail)
        for model,q in [('recorded',p),('zeroDQ',profile('zeroDQ'))]:
            e=q.copy()
            e[:,3]=adjust(q[:,3],deficit)
            e[:,4]=adjust(q[:,4],e[:,3]-q[:,3])
            for j in range(20):
                delays=overruns(e,phase=j*MS)
                gaps=np.flatnonzero(delays>250*MS)
                out.append(dict(assumption=kind,model=model,phase_ms=j,
                    moved=int((deficit>0).sum()),max_added_ms=float(deficit.max()/MS),
                    propagated=int((e[:,4]>q[:,4]+deficit).sum()),gaps=len(gaps),
                    first_seq=int(q[gaps[0]+1,0]) if len(gaps) else None,
                    longest_ms=float(delays.max()/MS)))
    return out
if __name__=='__main__':save(Path(sys.argv[1]),'跨钟',sweep())
