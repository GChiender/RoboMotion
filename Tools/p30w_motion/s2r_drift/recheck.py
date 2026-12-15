"""Repeat the frozen sensor study with a different observer, unchanged graph and physics."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import inertial as s,latch
from .run import g,write,sha,load,require,watch


def grid():
    return list(s.grid())+[(site,'DW',model,condition)
        for condition in ('common','common_slow','normal')
        for site in ['P83','P85','P88','P90'] if site!='P83' or condition!='normal'
        for model in ('sr9','fit1')]


def run(job):
    zero=True
    proof=[]
    class Sensor(latch.Track):
        def tick(self,t,active,x):
            answer=self.step(t,active,x,zero)
            proof.append([t,zero,self.watching,self.count,*(self.offset or [0.,0.])])
            return answer
    class Reading(watch.Bounded):
        def apply(self,c,q,v,mit):
            nonlocal zero
            zero=abs(c).max()<=1.e-10
            return super().apply(c,q,v,mit)
    with patch.object(s.imu,'Motion',Sensor),patch.object(watch,'Bounded',Reading):
        result=s.once(job)
    path=job[0]/result['trial']/result['row']['folder']/'watch.npz'
    with path.open('xb') as f:np.savez_compressed(f,record=proof)
    result['gate']=sha(path)
    return result


def main(data,src,cam,previous,out):
    g.d.offline()
    s.NOISE,evidence=s.idle(data)
    s.m.parent.route.original(cam)
    maps=load(src/'全部地图.json')
    jobs=grid()
    require(len(jobs)==len(set(jobs))==66 and sha(src/'SHA256SUMS')==s.m.OLD,'grid')
    out.mkdir()
    files=[Path(p.__file__) for p in (s,s.m,s.imu,latch,watch)]+[Path(__file__)]
    write(out/'冻结.json',dict(code={p.name:sha(p) for p in files},prior=sha(previous/'结果.json'),
        grid=jobs,source=sha(data),idle=evidence,design=sha(s.m.park.TEST/'latch.md')))
    for site,surface,model,trial in jobs:
        case='normal' if trial in ('normal','bias_clean') else 'common'
        folder=out/trial/case/'bounded'
        (folder/surface/'ramp').mkdir(parents=True,exist_ok=True)
        if not (folder/'地图.json').exists():write(folder/'地图.json',{k:v for k,v in maps.items() if k>='P81'})
    with ProcessPoolExecutor(14) as pool:rows=list(pool.map(run,[(out,cam,*j) for j in jobs]))
    write(out/'结果.json',rows)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
