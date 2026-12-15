"""Offline planner comparison and irregular transport while the learned correction is active."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import missions as r,audit
from .branch import m,g,sim,require,csv_out

SITES=('P102','P103','P108','P116')
OFFSETS=(-220,-200,0,80)
MODES=('hybrid','gpt')
P=Path(__file__)

def cases(src):
    result=[]
    for s in SITES:
        ref=src/'policy'
        item=m.load(ref/f'{s}_sr9.json')
        p,_=audit.locate(ref,item['entry'])
        require(m.sha(p/'actions.npz')==item['actions'],'pulse log')
        with np.load(p/'actions.npz') as z:
            log=z['log']
            index=int(np.flatnonzero((log[:,2:5]!=log[:,5:]).any(1))[0])*20
        for mode in MODES:
            for dt in (OFFSETS if mode=='hybrid' else (*OFFSETS,None)):
                result.append(dict(site=s,mode=mode,first=index,offset=dt,
                    last=None if dt is None else index+dt,name=f'{mode}_'+('clean' if dt is None else str(dt)),
                    baseline=item['entry']['row']['trace']))
    return result

def files():
    return {**r.files(),**{str(f.relative_to(g.ROOT)):m.sha(f) for f in [P,r.HERE.with_name('link.md'),
        Path(g.d.__file__),Path(audit.__file__),Path(sys.modules[sim.Safety.__module__].__file__)] if f.is_absolute()}}

def run(job):
    out,o,model,case=job
    original=g.d.simulate
    beat=[]
    deadline=case['last']
    class Fault(sim.Safety):
        def sample(self,t,visual,clear,heartbeat):
            value=deadline if deadline is not None and deadline<t<deadline+320 else heartbeat
            result=super().sample(t,visual,clear,value)
            beat.append([t,heartbeat,value,int(self.connected)])
            return result
    def select(args):
        require(args[4]=='hybrid' and args[5]=='normal','provider mode')
        return original((*args[:4],case['mode'],args[5]))
    folder=out/case['name']
    with patch.object(g.d,'simulate',select),patch.object(sim,'Safety',Fault):
        item=r.run((folder,o/'视觉/本台图像时序01',model,case['site'],'sr9','policy'))
    target=folder/(case['site']+'.npz')
    with target.open('xb') as f:np.savez_compressed(f,heartbeat=beat)
    return dict(plan=case,item=item,beat=m.sha(target))

def main(o,src,out,n):
    maps,model,meta=r.inputs(o,src/'训练')
    jobs=cases(src/'闭环')
    require(len(jobs)==36,'matrix')
    out.mkdir()
    m.write(out/'冻结.json',dict(jobs=jobs,code=files(),original=m.sha(src/'闭环/冻结.json'),model=r.POLICY))
    for k in sorted({a['name'] for a in jobs}):
        p=out/k/'policy/45/normal/normal/bounded'
        (p/'DW/ramp').mkdir(parents=True)
        m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:res=list(pool.map(run,[(out,o,model,a) for a in jobs]))
    m.write(out/'运行.json',res)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
