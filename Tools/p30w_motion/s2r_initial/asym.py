"""Development-only two-direction fit of one static, side-dependent effective model."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys
import numpy as np
import mujoco as mj
from .state_score import (source,runner,rollout,prefix,MS,measure,compare,p,write,csv_out,require,sha)
ROOT=(4.5,0.,.59,0.,1.,0.)
BOUND=((2.,7.),(.39,.79),(.60,1.40))
STEP=(1.,1.,.10,.1,.2,.2)
NAMES=('loss','loss_diff','hip','hip_diff','drag','drag_diff')
SEED=121251


def sides(a,b):return [a+b,a-b,a+b,a-b]


def domain(v):
    return len(v)==6 and all(lo-1e-9<=x<=hi+1e-9 for i,(lo,hi) in enumerate(BOUND)
                   for x in sides(*v[2*i:2*i+2]))


def train_case(n):
    require(n=='D1','no assessment sample may train')


def key(a):return tuple(round(float(v),6) for v in a)


def sweep():
    rng=np.random.default_rng(SEED)
    points=set()
    for j,d in enumerate(STEP):
        for v in (-2,-1.,-.5,.5,1.,2):
            x=list(ROOT)
            x[j]+=v*d
            if domain(x):points.add(key(x))
    for _ in range(80):
        x=[]
        for lo,hi in BOUND:
            a,b=rng.uniform(lo,hi,2)
            x.extend([(a+b)/2,(a-b)/2])
        points.add(key(x))
    return [ROOT,*sorted(points)]


def change(r,v):
    require(domain(v),'domain')
    w=r.world
    m=w.model
    for j,nm in enumerate(r.actor.driver.walk.names):
        require(nm[:2]==('FL','FR','RL','RR')[j%4],'axis order')
    m.dof_frictionloss[w.vi[4:12]]=sides(*v[:2])*2
    m.dof_armature[w.vi[:4]]=sides(*v[2:4])
    m.dof_damping[w.vi[12:]]=sides(*v[4:6])
    mj.mj_setConst(m,mj.MjData(m))


new_runner=lru_cache(maxsize=6)(runner)


def conditioned(inputs,n,j,v,age=2000,end='long'):
    _,b=source(inputs,n)
    r=new_runner(inputs,n)
    change(r,v)
    i,initial,clocks=prefix(inputs,n,j,age)
    stop=b['board'].searchsorted(int(b['edges'][j,1])-1000*MS) if end=='long' else len(b['board'])
    return i,rollout(r,i,stop,initial,'z',True,-.003)


def features(b,j,i,sim):
    z=compare(b,i,sim)
    m,_=measure(z,len(sim)-1)
    est=p.project(sim,b['order'])
    target=b['actual'][i:i+len(sim)]
    hz,ref=[p.frequency(x[1:,p.WHEELS]) for x in [est,target]]
    df=abs(hz-ref)
    cost=(m['leg']/.04+m['wheel']/2.+m['gyro']/.20+m['tilt']/1.+m['yaw']/3.)/5+.65*df/.04
    if not m['stable']:cost+=1e3
    return dict(hz=hz,reference=ref,cost=cost,**m)


def one(job):
    inputs,n,v=job
    train_case(n)
    _,b=source(inputs,n)
    vals=[]
    for j in (0,1):
        i,(sim,*_)=conditioned(inputs,n,j,v)
        vals.append(features(b,j,i,sim))
    loss=.35*sum(m['cost'] for m in vals)+.30*max(m['cost'] for m in vals)
    return v,loss,vals


def expand(done,top,scale):
    options=set()
    for v,c,z in top:
        for k,step in enumerate(STEP):
            for d in (-1,1):
                x=list(v)
                x[k]+=scale*d*step
                if domain(x) and key(x) not in done:options.add(key(x))
    return sorted(options)


def tune(inputs,out):
    out.mkdir()
    design=dict(root=ROOT,bounds=BOUND,step=STEP,seed=SEED,names=NAMES,
        code=sha(Path(__file__)),source=source(inputs,'D1')[1]['proof'],sweep=sweep(),
        scales=[.5,.25,.125],centers=3,baseline='z, -3mm, memory',
        stage='exploratory, after known D2 frequency signs; train on D1 only')
    write(out/'design.json',design)
    rows=[]
    chunks=[]
    done=set()
    pending=sweep()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for epoch,scale in enumerate([*design['scales'],0]):
            result=list(pool.map(one,[(inputs,'D1',v) for v in pending]))
            done.update(pending)
            rows.extend(result)
            rows.sort(key=lambda r:(r[1],r[0]))
            for v,s,parts in result:
                for j,m in enumerate(parts):
                    chunks.append(dict(epoch=epoch,turn='LR'[j],score=s,**dict(zip(NAMES,v)),**m))
            print(epoch,len(rows),rows[0][:2],[(round(m['hz'],4),round(m['wheel'],3)) for m in rows[0][2]],flush=True)
            if scale:pending=expand(done,rows[:design['centers']],scale)
    csv_out(out/'搜索.csv',chunks)
    write(out/'frozen.json',dict(best=rows[0][0],score=rows[0][1],rows=len(rows),
             trace=sha(out/'搜索.csv'),design=sha(out/'design.json')))


if __name__=='__main__':
    *a,d=map(Path,sys.argv[1:])
    tune(tuple(a),d/'双向拟合')
