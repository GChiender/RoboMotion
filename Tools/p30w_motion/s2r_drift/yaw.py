"""One change to the simulated approach only. Inputs contain no map identifier or truth."""
import math,sys,json
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_handoff import routes as run,score,unseen
from s2r_async.ground import sim,require,sha,load,ROOT

BASE=sim.gc.approach
MODES=('soft','firm','ease')
DELTA={'soft':.06,'firm':.14,'ease':.14}
PLAN=ROOT/'unit_tests/task_p30w_s2r_drift/yaw/plan.md'
FIT=[('P84','D',model,'ramp','normal') for model in ('sr9','fit1')]


def geometry(q,goal,h):
    along=(goal[0]-q[0])*math.cos(h)+(goal[1]-q[1])*math.sin(h)
    return along,sim.gc.wrap(h-sim.gc.heading(q))


def shape(u,along,e,mode):
    if u[0]<=0 or not .024<along<.20 or abs(e)<=math.radians(1):return u
    weight=min(1.,(abs(math.degrees(e))-1.)/.5)*min(1.,(.20-along)/.05)
    cmd=u.copy()
    cmd[2]+=math.copysign(weight*DELTA[mode],e)
    if mode=='ease' and along<.055:
        cmd[2]*=1-.8*weight*(.055-along)/.031
    cmd[2]=max(-.65,min(.65,cmd[2]))
    return cmd


def adjust(q,goal,h,permit,mode):
    require(mode in MODES,'mode')
    orig=BASE(q,goal,h,permit)
    return shape(orig,*geometry(q,goal,h),mode) if permit else orig


def grid():
    alljobs=[j for j in list(run.jobs())+list(unseen.grid()) if j[3]=='ramp']
    require(len(set(alljobs))==len(alljobs)==76,'design')
    return [x for x in alljobs if x not in FIT]


def archive(src):
    return {**load(src/'地图.json'),**load(src/'新图/地图.json')}


def prepare(src,cam,out):
    run.g.d.offline()
    run.route.original(cam)
    inputs={}
    for group in [src,src/'新图']:
        frozen=load(group/'冻结.json')
        require(frozen['layout']==sha(group/'地图.json'),'geometry')
        for f,k in frozen['files'].items():require(sha(ROOT/f)==k,f)
        inputs.update({str(f.relative_to(src)):sha(f) for f in (group/'冻结.json',group/'运行.json',
            group/'地图.json',group/'任务.csv')})
    require(archive(src)=={**run.g.rooms(),**unseen.extra()},'layouts')
    out.mkdir()
    sources={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),PLAN,Path(sys.modules[BASE.__module__].__file__),
          Path(sim.gc.variant.__file__),Path(score.__file__),Path(score.ground.__file__)]}
    run.write(out/'冻结.json',dict(inputs=inputs,sources=sources,fit=FIT,apply=grid(),coefs=DELTA,
        candidate_order=MODES,original_timing=run.route.MANIFEST,profile=run.route.PROFILES['goal']))


def locked(out,src,cam):
    run.g.d.offline()
    run.route.original(cam)
    design=load(out/'冻结.json')
    for f,k in design['sources'].items():require(sha(ROOT/f)==k,f)
    for f,k in design['inputs'].items():require(sha(src/f)==k,f)
    require(design['apply']==list(map(list,grid())) and design['fit']==list(map(list,FIT)),'design changed')


def generate(job):
    out,cam,mode,args=job
    logs=[]
    def control(q,goal,h,permit):
        u=BASE(q,goal,h,permit)
        a,e=geometry(q,goal,h)
        y=shape(u,a,e,mode) if permit else u
        logs.append((len(logs)*20,int(permit),q[0],q[1],sim.gc.heading(q),*goal,h,a,e,*u,*y))
        return y
    with patch.object(sim.gc,'approach',control):r=run.run((out,cam,*args))
    d=out/r['surface']/r['rule']/r['folder']
    with (d/'接近.npz').open('xb') as f:np.savez_compressed(f,log=logs)
    run.write(d/'改动.json',dict(mode=mode,calls=len(logs),sha=sha(d/'接近.npz')))
    return r


def setup(src,out,jobs):
    out.mkdir()
    run.write(out/'地图.json',archive(src))
    for _,s,_,b,_ in jobs:(out/s/b).mkdir(parents=True,exist_ok=True)


def fit(src,cam,out):
    locked(out,src,cam)
    work=[]
    for mode in MODES:
        p=out/mode
        setup(src,p,FIT)
        work.extend([(p,cam,mode,j) for j in FIT])
    with ProcessPoolExecutor(6) as pool:results=list(pool.map(generate,work))
    for i,mode in enumerate(MODES):run.write(out/mode/'运行.json',results[i*2:i*2+2])


if __name__=='__main__':{'freeze':prepare,'fit':fit}[sys.argv[1]](*map(Path,sys.argv[2:]))
