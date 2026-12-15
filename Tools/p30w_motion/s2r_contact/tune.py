"""Wheel fit frozen. Tune leg dynamics using D1 only, scoring on the original board times."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys,json
import numpy as np
import mujoco as mj
from .transfer import model,require,sha,write,csv_out
from . import body as b
BASE=(.59,0.,0.,4.5,-1.,.7)
BOUNDS=[(.12,.35,.59,.83),(0.,.07,.18,.32),(0.,.03,.08,.18),(0.,2.,4.5,7.),
         (-1.,0.,3.,5.5,8.),(.5,.6,.7,.9)]
TRAIN=['D1L','D1R']


def cost(rows):
    require([(r['source'],r['n']) for r in rows]==[('D1L',4000),('D1R',4100)],'training scope')
    values=[(r['position']/.02)**2+(r['speed']/.15)**2+(r['gyro']/.05)**2+r['tilt']**2
            +(r['peak']/3.)**2+(r['worst_leg']/.02)**2+(r['worst_wheel']/.15)**2 for r in rows]
    require(np.isfinite(values).all(),'nonfinite')
    return float(np.mean(values))


def make(wheels,p):
    bot,par=model(wheels,'sr9')
    hip,thigh,calf,f,ms,mu=p
    m=bot.model
    for n in b.D.JOINTS:
        i=m.joint(n).dofadr[0]
        leg,part,_=n.split('_')
        if part=='foot':
            m.geom(leg+'_foot_0').friction[0]=mu
            continue
        if ms!=-1.:par[n]['delay_ms']=ms
        m.dof_armature[i]={'hip':hip,'thigh':thigh,'calf':calf}[part]
        if part!='hip':m.dof_frictionloss[i]=f
    if (hip,thigh,calf)!=BASE[:3]:mj.mj_setConst(m,mj.MjData(m))
    return bot,par


@lru_cache(maxsize=10)
def get(src,name):
    return b.load(src,name)


def trial(args):
    src,name,wheels,p,out,tag=args
    x=get(src,name)
    bot,par=make(wheels,p)
    t=x['t']
    idx=b.epochs(t,t[0],t[-1],100)
    d=b.join([b.segment(bot,par,x,i,100,False,out is not None) for i in idx])
    r=dict(source=name,n_windows=len(idx),**b.summary(d))
    if out:
        path=out/(name+'_'+tag+'.npz')
        with path.open('xb') as f:np.savez_compressed(f,**d)
        r.update(file=path.name,sha256=sha(path))
    return r


def vary(p):
    return [(*p[:i],v,*p[i+1:]) for i,axis in enumerate(BOUNDS) for v in axis]


def run(src,fit,prior,out):
    out.mkdir()
    wheel=json.loads(fit.read_text())['models']['fit1']
    rng=np.random.default_rng(307)
    first=sorted(set(vary(BASE)+[tuple(float(rng.choice(y)) for y in BOUNDS) for _ in range(60)]))
    write(out/'plan.json',dict(seed=307,grid=BOUNDS,order=['hip','thigh','calf','friction','leg_ms','mu'],
        base=BASE,first=first,wheel=wheel,fit=sha(fit),src=sha(src/'inputs.json'),code=sha(Path(__file__)),
        select='random 60 + one-axis controls, then two local sweeps from top 2',velocity='zero',train=TRAIN))
    results={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        configs=first
        for rnd in range(3):
            jobs=[(src,n,wheel,p,None,None) for p in configs for n in TRAIN]
            rows=list(pool.map(trial,jobs))
            for i,p in enumerate(configs):
                pair=rows[2*i:2*i+2]
                results[p]=dict(loss=cost(pair),legs=p,phase=rnd,rows=pair)
            order=sorted(results,key=lambda k:(results[k]['loss'],k))
            configs=sorted(set(vary(order[0])+vary(order[1]))-set(results))
            print(rnd,len(results),order[0],results[order[0]]['loss'],flush=True)
        win=order[0]
        write(out/'grid.json',[results[k] for k in order])
        write(out/'frozen.json',dict(wheel=wheel,legs=win,control=BASE,n=len(order),loss=results[win]['loss'],initial=results[BASE]['loss']))
        locked=json.loads((out/'frozen.json').read_text())
        names=list(json.loads((src/'inputs.json').read_text())['data'])
        options=dict(selected=locked['legs'],control=locked['control'])
        for i,name in enumerate(['hip','thigh','calf','friction','delay','mu']):
            if win[i]!=BASE[i]:options['omit_'+name]=[*win[:i],BASE[i],*win[i+1:]]
        jobs=[(src,n,locked['wheel'],p,out,tag) for tag,p in options.items() for n in names]
        final=list(pool.map(trial,jobs))
    for r,job in zip(final,jobs):
        r.update(tag=job[-1])
        if r['tag']=='control':
            with np.load(prior/(r['source']+'_zero_fit1.npz')) as a,np.load(out/r['file']) as d:
                for key in a:np.testing.assert_array_equal(a[key],d[key])
    csv_out(out/'锁定评估.csv',final)
    write(out/'variants.json',options)
    for tag in options:
        for side in ['D1','D2','C']:
            sel=[r for r in final if r['source'].startswith(side) and r['tag']==tag]
            print(tag,side,*[round(float(np.mean([v[k] for v in sel])),4)
                             for k in ('worst_leg','speed','gyro','tilt','yaw','passed')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
