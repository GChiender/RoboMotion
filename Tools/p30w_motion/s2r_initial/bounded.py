"""Joint screening of the nominal and 2 second lead-in autonomous controllers."""
from pathlib import Path
from itertools import product
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
from .asym_eval import autonomous,increment
from .asym import ROOT,NAMES
from .state_score import source,MS,sha,csv_out,write,load,read,p,require,yaw,compare

LIMIT=(1.,.1,.2)
SEED=840137


def allowed(v):
    return len(v)==6 and all(abs(v[2*i]-ROOT[2*i])+abs(v[2*i+1])<=limit+1e-12
                           for i,limit in enumerate(LIMIT))


def admit(names):
    require(set(names)==set(p.TRAIN),'only D1 and slow development')


def accept(ratios):
    return len(ratios)==3 and max(ratios)<=1. and min(ratios)<1.


def candidates():
    rng=np.random.default_rng(SEED)
    cases={(4.5,f,.59,h,1.,d) for f,h,d in product([-.5,0.,.5,1.],[-.05,0.,.05,.1],[-.1,0.,.1,.2])}
    for _ in range(36):
        v=[]
        for i,l in enumerate(LIMIT):
            center=rng.uniform(-.4,.4)*l
            v.extend([round(ROOT[2*i]+center,5),round(rng.uniform(-.9,.9)*(l-abs(center)),5)])
        cases.add(tuple(v))
    return [ROOT,*sorted(cases-{ROOT})]


@lru_cache(maxsize=6)
def reference(inputs,n):
    raw,b=source(inputs,n)
    t=raw['imu_board_ns']
    offset=b['board'][0]
    angle=np.interp(b['board']-offset,t-offset,yaw(raw['imu'][:,6:10]))
    return b,angle-angle[0]


def task(job):
    inputs,n,mode,v,dest,tag=job
    if dest is None:require(n in p.TRAIN,'historical leak')
    b,angle=reference(inputs,n)
    sim,mit=autonomous(inputs,n,tag,v,mode)
    if v==ROOT and mode=='reset':
        np.testing.assert_array_equal(sim,b['sim'])
    e,g,q,t,stable=compare(b,0,sim)
    angles=yaw(sim[:,[4,5,6,3]])
    a=np.degrees(angles-angles[0]-angle)
    rms=lambda x:float(np.mean(x**2)**.5)
    en=np.mean(e**2,axis=0)**.5
    omega=np.mean(g**2,axis=0)**.5
    leg,wheel,gyro,tilt,yawerr=rms(e[:,p.LEGS]),rms(e[:,p.WHEELS]),rms(g),rms(t),rms(a)
    perf=leg/.05+wheel/2.+gyro/.2+tilt+1.5*yawerr/4.+.35*np.max(en/p.LIMIT)/15.
    if not stable.all():perf+=1e4
    k=dict(source=n,history=mode,tag=tag,**dict(zip(NAMES,v)))
    out=dict(**k,score=perf,leg=leg,wheel=wheel,gyro=gyro,gmax=omega.max(),tilt=tilt,peak=t.max(),
            yaw=yawerr,causal_yaw=rms(q),final_deg=np.median(a[-25:]),axes=int(sum(en<=p.LIMIT)),
            stable=int(stable.all()),peak_leg=max(en[p.LEGS]),peak_wheel=max(en[p.WHEELS]))
    if dest is not None:
        f=dest/f'{n}_{mode}_{tag}.npz'
        with f.open('xb') as stream:
            np.savez_compressed(stream,sim=sim,mit=mit,board=b['board'],angle=angle,
                actual=b['actual'],imu=b['imu'],axis_names=b['axis_names'],order=b['order'])
        out.update(file=f.name,sha256=sha(f))
    return out


def vector(r):return tuple(r[k] for k in NAMES)


def train(inputs,d):
    cases=candidates()
    admit(p.TRAIN)
    require(all(allowed(v) for v in cases),'limits')
    write(d/'plan.json',dict(seed=SEED,grid=cases,params=NAMES,train=p.TRAIN,review=p.TEST,
          source=sha(Path(__file__)),limit=LIMIT))
    with ProcessPoolExecutor(max_workers=6) as pool:
        scores=list(pool.map(task,[(inputs,'D1','reset',v,None,'screen') for v in cases]))
        csv_out(d/'初筛.csv',scores)
        finalists=[ROOT,*[vector(r) for r in sorted(scores,key=lambda v:v['score']) if vector(r)!=ROOT][:8]]
        print('screen',len(cases),min(x['score'] for x in scores),flush=True)
        mixed=list(pool.map(task,[(inputs,n,mode,v,None,'train') for n in p.TRAIN
                 for mode in ('reset','recent') for v in finalists]))
    csv_out(d/'复筛.csv',mixed)
    cost={(r['source'],r['history'],vector(r)):r['score'] for r in mixed}
    ranking=[]
    for v in finalists[1:]:
        ratios=[float(np.mean([cost[n,m,v]/cost[n,m,ROOT] for m in ('reset','recent')])) for n in p.TRAIN]
        largest=max(cost[n,m,v]/cost[n,m,ROOT] for n in p.TRAIN for m in ('reset','recent'))
        ranking.append(dict(v=v,ratio=ratios,meets=accept(ratios),rank=.6*largest+.4*np.mean(ratios)))
    winner=min(ranking,key=lambda r:(not r['meets'],r['rank']))
    write(d/'frozen.json',dict(winner=winner,ranking=ranking,proof={k:sha(d/k) for k in ['初筛.csv','复筛.csv','plan.json']}))
    print(winner,flush=True)


def run(inputs,base):
    d=base/'有界自主'
    d.mkdir()
    train(inputs,d)
    f=load(d/'frozen.json')
    win=tuple(f['winner']['v'])
    former=tuple(load(base/'双向拟合/frozen.json')['best'])
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(task,[(inputs,n,m,v,d,tag) for n in p.TRAIN+p.TEST for m in ('reset','recent')
                 for tag,v in [('baseline',ROOT),('candidate',win),('asymmetric',former)]]))
    csv_out(d/'复验.csv',results)
    points=read(base/'双向复验/视点.csv')
    a=[];c=[]
    for r in results:
        n=r['source']
        key=dict(source=n,tag=r['tag'],history=r['history'])
        with np.load(d/r['file']) as z:
            t=z['board']
            q=z['sim']
            ang=np.degrees(yaw(q[:,[4,5,6,3]]))
            err=np.sqrt(np.mean((p.project(q,z['order'])-z['actual'])**2,axis=0))
            for nm,x,v in zip(p.contact.NAMES,err,p.LIMIT,strict=True):
                a.append(dict(**key,joint=nm,rmse=x,limit=v,passed=int(x<=v)))
            for point in points:
                if n!='D'+str((int(point['event'])+1)//2):continue
                i,j=int(point['start_ns']),int(point['return_ns'])
                if i<t[0] or j>t[-1]:continue
                c.append(dict(**key,event=point['event'],turns=point['turns'],i=point['i'],start_ns=i,end_ns=j,
                              delta=increment(t,ang,i,j)-float(point['degree'])))
    require(len(a)==576 and len(c)==576,'coverage')
    csv_out(d/'逐轴.csv',a)
    csv_out(d/'双摄.csv',c)


if __name__=='__main__':
    *inputs,base=map(Path,sys.argv[1:])
    run(tuple(inputs),base)
