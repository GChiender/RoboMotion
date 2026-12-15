"""Extend the observation after transport expiry. Preserve every original physical sample."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import link,link_check,missions as r,audit
from .branch import sim,m,g,require,csv_out
from s2r_dispatch import extend

def evaluate(job):
    o,src,orig,out,network,maps,period,case=job
    s=case['site']
    with patch.object(sim,'Conservative',extend.Later):
        b=link.run((out,o,network,case))
    a=link_check.verify_one((o,src,out,network,maps,period,b))
    pre=orig/case['name']/'policy'
    post=out/case['name']/'policy'
    t0=audit.locate(pre,m.load(pre/(s+'_sr9.json'))['entry'])[1]
    t1=audit.locate(post,b['item']['entry'])[1]
    with np.load(t0/'trace.npz') as x,np.load(t1/'trace.npz') as y:
        for field in ('plant','command','requested','observations','mit','torques','warm','forces','pairs'):
            old=x[field]
            require(np.array_equal(old,y[field][:len(old)]),'changed '+field)
        before=len(x['plant']);after=len(y['plant'])
        require(after>=before,'duration')
    with np.load(t1.parent/'hold.npz') as z:
        sp,spin=z['peak_xy'][160:],z['peak_spin'][160:]
        ok=(sp<=.01)&(spin<=.05)
        k=a['expired']//20
        missed=np.flatnonzero(~ok[k:])+k
        start=int(missed[-1]+1 if len(missed) else k)
        a.update(original_trace=m.sha(t0/'trace.npz'),extra_ms=(after-before)*20,original_window_ms=(before-k)*20,
            extended_ms=(after-k)*20,tail_still_ms=(after-start)*20,tail_2s_ok=int(after-start>=100),
            final_proof=(start+25-k)*20 if start+25<=after else None)
    return b,a

def main(o,src,out,n):
    orig=src/'失联'
    maps,network,meta=r.inputs(o,src/'训练')
    grid=[s for s in link.cases(src/'闭环') if s['last'] is not None]
    out.mkdir()
    sources={str(f.relative_to(g.ROOT)):m.sha(f) for f in [Path(__file__),Path(link_check.__file__),Path(extend.__file__)]}
    m.write(out/'冻结.json',dict(previous=m.sha(orig/'运行.json'),additional=sources,jobs=grid,code=link.files()))
    for key in sorted(set(a['name'] for a in grid)):
        p=out/key/'policy/45/normal/normal/bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(evaluate,[(o,src,orig,out,network,maps,meta['noise_ticks'],a) for a in grid]))
    m.write(out/'运行.json',[b for b,a in results])
    rows=[a for b,a in results]
    for a in rows:
        require(len({x['trace'] for x in rows if x['site']==a['site'] and x['offset']==a['offset']})==1,'cross-mode')
    csv_out(out/'延长.csv',rows)
    print(len(rows),'additional stop observations')
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
