"""Free motion under original SR9 clocks. C-only selection, D replay without resets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,tempfile
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_stride import stride,slip,slip_replay as geom
from s2r_stride.stride import HERE,phase,base,free,contact,DEV,CHECK,MS,require,sha,table,load,write
from s2r_stride.traction import label
from s2r_prefix import score,turns
from . import rate
from .rate import GRID
REF=HERE/'阻抗'
MANIFEST='c2e95bac423d22dda721024bb0d7b276996afd9776f2ac6ab701a74cb14b9019'
TASK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_clearview/rate'

def run(job):
    dest,key,a,p,plan,lead,i=job
    phase.WORK=base.policy_clock.WORK=HERE
    main=stride.runner
    advance=mj.mj_step
    holds=[]
    steps=0
    count=40*len(stride.W.grid(a['t'],lead))
    log=np.empty((count,4,4))
    def prep(*args):
        r=main(*args)
        w=r.world
        require(np.all(w.limit[-4:]==rate.TORQUE) and w.model.opt.timestep==.0005,'wheel limits')
        holds.append((w,w.ai[-4:],w.vi[-4:]))
        return r
    def integrate(m,d):
        nonlocal steps
        if not holds:return advance(m,d)
        w,ai,vi=holds[0]
        require(m is w.model,'physics instance')
        tau=d.ctrl[ai]
        omega=d.qvel[vi]
        u=rate.limit(tau,omega,i)
        if i:d.ctrl[ai]=u
        advance(m,d)
        log[steps]=omega,tau,u,d.actuator_force[ai]
        steps+=1
    with patch.object(stride,'runner',prep),patch.object(mj,'mj_step',integrate):
        z=stride.simulate(a,p,plan,lead,'plain',(0.,0.))
    (w,_,_),=holds
    require(steps==count==len(z['body'])*20,'physics')
    np.testing.assert_array_equal(log[:,2],log[:,3])
    stats=rate.stats(log[:,0],log[:,1],log[:,2],w.model.opt.timestep)
    _,v,_=geom.kinematics(w,z['axes'],z['x'])
    z['pair']=slip.pair_bound(v['centre'],v['edge'])
    f=dest/label(key,lead,i)
    with f.open('xb') as fd:np.savez_compressed(fd,**z)
    digest=sha(f)
    if not stats['edits']:
        ref=REF/label(key,lead,0)
        require(sha(ref)==load(REF/'回执.json')['files'][ref.name],'historical file')
        with np.load(ref) as prior:
            for field in z:np.testing.assert_array_equal(z[field],prior[field])
        require(digest==sha(ref),'bitwise replay')
    print(f.name,digest[:10],steps,stats["edits"],flush=True)
    return f.name,(digest,stats)

def simulate(folder,keys,choices,n):
    phase.WORK=base.policy_clock.WORK=HERE
    jobs=[]
    for k,raw,a,_ in free.source(keys):
        for lead in ((0,) if keys==DEV else (0,1750)):
            p,plan,_=stride.seed_plan(k,raw,a,lead)
            jobs.extend((folder,k,a,p,plan,lead,i) for i in choices)
    with ProcessPoolExecutor(n) as pool:
        return dict(pool.map(run,jobs))

def assess(folder,keys,choices,hashes):
    phase.WORK=base.policy_clock.WORK=HERE
    runs=[];axes=[];stops=[];times=[]
    for k,raw,a,events in free.source(keys):
        obs,walk,_,_=geom.states(raw,dict(t=a['t'],axes=a['names']))
        w=phase.independent(a['cmd'],a['t'],base.old.LAG,a['params']).world
        _,v,_=geom.kinematics(w,a['names'],obs)
        actual=slip.pair_bound(v['centre'],v['edge'])[walk]
        it=raw['raw_imu_send_ns']
        for lead in ((0,) if keys==DEV else (0,1750)):
            for i in choices:
                f=folder/label(k,lead,i)
                digest,stats=hashes[f.name]
                require(sha(f)==digest,'trace')
                with np.load(f) as fd:z=dict(fd)
                np.testing.assert_array_equal(z['t'],a['t'])
                np.testing.assert_array_equal(z['axes'],a['names'])
                meta=dict(series=k,lead=lead,trial=i,mode=GRID[i][0],cap_W=GRID[i][1])
                metrics,motors=score.by_time(z,score.aligned(raw,z),meta)
                row,=[r for r in metrics if r['window']=='total']
                axes.extend(motors)
                times.extend(metrics)
                stop=[]
                for name,at in events.items():
                    cut=at+np.array([0,400])*MS
                    sl=slice(it.searchsorted(at)-1,it.searchsorted(cut[-1])+1)
                    real=turns.angles(it[sl],raw['raw_imu'][sl,6:10],cut)[0]
                    sim=turns.angles(a['t'],z['x'][:,[4,5,6,3]],cut)[0]
                    stop.append(abs(sim-real))
                    stops.append(dict(**meta,event=name,board_ns=int(at),real=real,sim=sim,error=sim-real))
                pair=z['pair'][walk]
                take=np.arange(len(a['t']))*2+lead//10
                loads=z['loads_N'][take][walk]
                two=(loads>10).sum(axis=1)>=2
                runs.append(dict(**row,stop=np.mean(stop),worst_stop=max(stop),walk_n=len(pair),
                         real_bound=np.median(actual),sim_bound=np.median(pair),
                         sim_bound_two=np.median(pair[two]),two_loaded=two.sum(),
                         min_height=z['body'][:,2].min(),digest=digest,**stats))
    return runs,axes,stops,times

def choose(runs):
    arr=[]
    if len(runs)!=len(GRID)*len(DEV):raise ValueError('full development split')
    for i in range(len(GRID)):
        rows=[r for r in runs if r['trial']==i]
        if [(r['series'],r['lead']) for r in rows]!=[(k,0) for k in DEV]:
            raise ValueError('development only')
        arr.append([np.mean([r[s] for r in rows]) for s in contact.METRICS])
    ranks=contact.losses(arr)
    active=[i for i in range(2,len(GRID)) if any(r['edits'] and r['trial']==i for r in runs)]
    selected=min(active or [6],key=ranks.__getitem__)
    top=int(ranks.argmin())
    return selected,[dict(trial=i,mode=a,cap_W=b,loss=ranks[i],
                          chosen=int(i==selected),best_overall=int(i==top),
                          **dict(zip(contact.METRICS,arr[i]))) for i,(a,b) in enumerate(GRID)]

def main(folder,out,n):
    require(sha(REF/'回执.json')==MANIFEST and 1<=n<=4 and mj.__version__=='3.3.7','inputs')
    out.mkdir()
    inputs={p.name:sha(p) for p in [Path(__file__),TASK/'plan.md',
        *(Path(o.__file__) for o in (rate,score,stride,geom,free,turns,slip,contact))]}
    write(out/'设计.json',dict(code=inputs,grid=GRID,sr9_manifest=MANIFEST,mujoco=mj.__version__,device=False))
    cids=list(range(len(GRID)))
    ch=simulate(folder,DEV,cids,n)
    c=assess(folder,DEV,cids,ch)
    pick,ranks=choose(c[0])
    table(out,'开发排序',ranks)
    ids=[0,1,pick]
    write(out/'冻结.json',dict(plan=sha(out/'设计.json'),selection=sha(out/'开发排序.csv'),
                            development=ch,compare=ids))
    pin=sha(out/'冻结.json')
    print('FROZEN',ids,pin,flush=True)
    dh=simulate(folder,CHECK,ids,n)
    d=assess(folder,CHECK,ids,dh)
    require(sha(out/'冻结.json')==pin,'selection drift')
    for name,rows,extra in zip(('总表','逐轴','停车','分时'),c,d):
        table(out,name,rows+extra)
    allrows=c[0]+d[0]
    write(out/'回执.json',dict(frozen=pin,history=dh,controls=sum(r['edits']==0 for r in allrows),
        count=len(allrows),passed=sum(int(r['passed']) for r in allrows),selected=pick,
        steps=sum(r['steps'] for r in allrows),edits=sum(r['edits'] for r in allrows),
        tables={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    print('SCORED',pick,len(allrows),flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='p30w-rate-') as tmp:
        main(Path(tmp),Path(sys.argv[1]),int(sys.argv[2]))
