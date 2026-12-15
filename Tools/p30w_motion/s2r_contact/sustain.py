"""Follow-up diagnostic after long-horizon failure. No policy or telemetry from D2 is used for fitting."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import numpy as np
from . import full as f, tune,body
from .selection import require,sha,write,MS
from s2r_recheck.rotate import csv_out
FIT=['D1','D1R']


def rank(rows):
    require([x['name'] for x in rows]==FIT,'fit scope')
    t=[min(5.,x['tip_s'] if x['tip_s'] is not None else 5.) for x in rows]
    quality=[r['gyro']/.05+r['worst_leg']/.02+r['speed']/.15+r['yaw']/3.+r['tilt'] for r in rows]
    return -min(t),-sum(t),max(quality),sum(quality)


@lru_cache(maxsize=2)
def load(src,path,name):
    require(name in FIT,'first pair only')
    R=body.load(src,'D1L')['R']
    a,x=f.data(None,name,path,None,R)
    n=x['t'].searchsorted(a+5000*MS)
    return a,x,n


def train(job):
    src,raw,wheels,legs,name=job
    a,x,n=load(src,raw,name)
    # Measure the exact tilt event. Up is invariant to global heading.
    read=f.gravity.sensor
    tip=[]
    def sensor(v,r):
        y=read(v,r)
        i=f.first_tip(y['quat_xyzw'])
        tip.append(float((y['t_ns'][i]-a)/1e9) if i is not None else None)
        return y
    bot,par=tune.make(wheels,legs)
    with patch.object(f.gravity,'sensor',sensor):
        d=body.segment(bot,par,x,0,n,False)
    end=1000*MS if tip[0] is None else min(1000*MS,int(tip[0]*1e9)-1)
    require(end>0,'unstable before start')
    return dict(name=name,tip_s=tip[0],span_ms=end/1e6,**f.scores(d,a,a+end))


def run(src,raw,prev,frozen,pol,out):
    start=json.loads(frozen.read_text())
    wheel=start['wheel']
    old=json.loads((src/'inputs.json').read_text())['data']
    out.mkdir()
    seed=tuple(start['legs'])
    alt=(.35,0.,.18,4.5,-1.,.7)
    rng=np.random.default_rng(382)
    trial=sorted(set(tune.vary(tune.BASE)+tune.vary(seed)+tune.vary(alt)+
           [tuple(float(rng.choice(v)) for v in tune.BOUNDS) for _ in range(30)]))
    write(out/'plan.json',dict(train=FIT,seed=382,source=sha(frozen),code=sha(Path(__file__)),raw=sha(raw),
        candidates=trial,bounds=tune.BOUNDS,stages=2,rank='worst duration then sum then worst and total prefix error'))
    history={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for step in range(2):
            results=list(pool.map(train,[(src,raw,wheel,p,k) for p in trial for k in FIT]))
            for i,p in enumerate(trial):
                pair=results[2*i:2*i+2]
                history[p]=dict(legs=p,stage=step,rank=rank(pair),rows=pair)
            ranked=sorted(history,key=lambda k:(history[k]['rank'],k))
            print(step,len(ranked),ranked[0],history[ranked[0]]['rank'],flush=True)
            trial=sorted(set(tune.vary(ranked[0])+tune.vary(ranked[1]))-set(history))
        write(out/'search.json',[history[k] for k in ranked])
        write(out/'frozen.json',dict(n=len(ranked),wheel=wheel,legs=ranked[0],rank=history[ranked[0]]['rank']))
        p=json.loads((out/'frozen.json').read_text())['legs']
        params=('duration',wheel,p)
        runs=list(pool.map(f.autonomous,[(raw,pol,out,g,*params) for g in (1,2)]))
        write(out/'policy.json',runs)
        names=['D1','D2','D1R','D2R',*[n for n in old if n.startswith('C')]]
        values=list(pool.map(f.motion,[(src,raw,prev,old,out,params[0],k,wheel,p) for k in names]))
    for record in runs:print('policy',record['group'],record['pass_count'],record['yaw_rmse_deg'],record['worst_wheel_rmse'])
    for r,y in values:
        print(r['name'],r['tip_s'])
        if r['name'] in FIT:
            target=history[ranked[0]]['rows'][FIT.index(r['name'])]
            if target['tip_s'] is None:require(r['tip_s'] is None or r['tip_s']>=5.,'early tip')
            else:require(abs(r['tip_s']-target['tip_s'])<1e-9,'nonrepeatable tip')
            record=next(t for t in y if t['until']==1.)
            for k in ('gyro','yaw','tilt','speed','position'):np.testing.assert_allclose(record[k],target[k],rtol=0,atol=1e-12)
    csv_out(out/'连续积分.csv',[r for r,y in values])
    csv_out(out/'前段对照.csv',[row for r,y in values for row in y])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
