"""Causal forecasts, fixed error windows. No autonomous claims after a measured reset."""
import sys,itertools,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from s2r.contact import tilt_error
from s2r_contact.catalog import read,csv_out,write,load
from .state import runner,source,history,rollout,MS,p,require,sha,yaw
REF=('zero',0.,1.)
CAND=list(itertools.product(['zero','z','xyz'],[-.003,-.0015,0.,.0015],[.70,.85,1.,1.15,1.30,1.45]))
PRES=(1000,1400,2000,2600)
SPAN=(200,1000,3000)
cached=lru_cache(maxsize=6)(runner)


def signed(n,k):
    return n+'LR'[k] if n.startswith('D') else n


def rank(scores):
    require(set(scores)==set(p.TRAIN),'development only')
    return .70*scores['D1']+.15*(scores['CL2']+scores['CR1'])


def loss(r):
    require(r['stable'],'unstable')
    return (r['leg']/.03+r['wheel']/.60+r['gyro']/.15+r['tilt']/.8+r['yaw']/2.)/5


def relative_angle(a,b):
    x=yaw(a)-yaw(b)
    return np.degrees(x-x[0])


def passes(v):
    require(np.isfinite(v).all() and v.shape==(16,),'axis check')
    return int((v<=p.LIMIT).sum())


def summary(values,actual,imu,order):
    """Return velocity and pose errors at each common 20 ms, including unscored launch."""
    q=values[:,[4,5,6,3]]
    m=imu[:,6:10]
    ang=relative_angle(q,m)
    tilt=tilt_error(q,m)
    stable=(values[:,2]>.25)&((q[:,:2]**2).sum(1)<(1-np.cos(np.pi/4))/2)
    return p.project(values,order)-actual,values[:,7:10]-imu[:,3:6],ang,tilt,stable


def measure(d,n):
    require(n>=1 and all(len(v)>n for v in d),'too short')
    err,g,a,t,h=[v[1:n+1] for v in d]
    rms=lambda x:float(np.mean(x*x)**.5)
    axes=np.mean(err**2,axis=0)**.5
    omega=np.mean(g**2,axis=0)**.5
    ticks=passes(axes)
    return dict(samples=n,leg=rms(err[:,p.LEGS]),wheel=rms(err[:,p.WHEELS]),yaw=rms(a),
          end=float(a[-1]),gyro=rms(g),gx=omega[0],gy=omega[1],gz=omega[2],tilt=rms(t),peak=float(t.max()),
          leg_max=axes[p.LEGS].max(),wheel_max=axes[p.WHEELS].max(),axes=ticks,
          pose_ok=int(t.max()<=3 and rms(t)<=1 and omega.max()<=.05),
          stable=int(np.all(h))),axes


@lru_cache(maxsize=160)
def prefix(inputs,n,j,ms):
    raw,b=source(inputs,n)
    t=b['board']; a=int(b['edges'][j,0])
    i=t.searchsorted(a+ms*MS)
    return i,*history(raw,b,i)


def forecast(inputs,n,j,ms,spec,duration=3000,memory=True):
    raw,b=source(inputs,n)
    i,initial,clocks=prefix(inputs,n,j,ms)
    stop=i+1+duration//20 if duration else len(b['board'])
    r=cached(inputs,n)
    mode,z,damping=spec
    require(tuple(spec) in CAND,'grid')
    r.world.model.dof_damping[r.vi[12:]]=damping
    sim,mit,xyz,note=rollout(r,i,stop,initial,mode,memory,z)
    return sim,mit,xyz,note


def compare(b,i,sim):
    sl=slice(i,i+len(sim))
    return summary(sim,b['actual'][sl],b['imu'][sl],b['order'])


def run(job):
    inputs,n,spec=job
    require(n in p.TRAIN,'training only')
    _,b=source(inputs,n)
    scores=[]
    for j,(a,end) in enumerate(b['edges']):
        for ms in (PRES if n=='D1' else (1000,2000)):
            i,*_=prefix(inputs,n,j,ms)
            sim,*_=forecast(inputs,n,j,ms,spec)
            d=compare(b,i,sim)
            for h in SPAN:
                m,_=measure(d,h//20)
                scores.append(dict(segment=signed(n,j),init=ms,horizon=h,velocity=spec[0],dz=spec[1],
                     damping=spec[2],cost=loss(m) if m['stable'] else 1e4,**m))
    score=float(np.mean([v['cost'] for v in scores]))
    print(n,*spec,round(score,4),flush=True)
    return n,spec,score,scores


def tune(inputs,out):
    out.mkdir()
    names=['state.py','state_score.py']
    design=dict(train=p.TRAIN,regression=p.TEST,grid=CAND,horizons=SPAN,fast=PRES,slow=[1000,2000],
          code={v:sha(Path(__file__).with_name(v)) for v in names},
          inputs={k:source(inputs,k)[1]['proof'] for k in p.TRAIN})
    write(out/'design.json',design)
    with ProcessPoolExecutor(max_workers=5) as pool:
        first=list(pool.map(run,[(inputs,'D1',v) for v in CAND]))
        csv_out(out/'fast.csv',[r for *_,rows in first for r in rows])
        order=[v for _,v,*rest in sorted(first,key=lambda x:x[2])]
        finalists=list(dict.fromkeys([REF,*order[:8]]))
        slow=list(pool.map(run,[(inputs,n,v) for n in p.TRAIN[1:] for v in finalists]))
    csv_out(out/'slow.csv',[r for *_,rows in slow for r in rows])
    items={(n,v):s for n,v,s,rows in first+slow}
    ranking=[]
    for spec in finalists:
        relative={n:items[n,spec]/items[n,REF] for n in p.TRAIN}
        ranking.append(dict(spec=spec,score=rank(relative),relative=relative))
    freeze=dict(winner=min(ranking,key=lambda s:s['score']),list=ranking,proof={f:sha(out/f) for f in
        ['design.json','fast.csv','slow.csv']})
    write(out/'freeze.json',freeze)
    print('frozen',freeze['winner'])


if __name__=='__main__':
    *paths,base=map(Path,sys.argv[1:])
    base.mkdir()
    tune(tuple(paths),base/'开发')
