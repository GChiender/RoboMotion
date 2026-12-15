"""Measure parameter sensitivity in a free closed loop under original SE2 commands."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_coast.load_contact import wheel_ids
from s2r_prefix import run as prior,score,turns
from s2r_sweep.clock_review import table
from . import free
from .free import MS,DEV,CHECK,phase,base,require,sha
from .context import HERE,load,write

BASE=(.7,5,.59)
GRID=[BASE]+[p for p in product((.55,.7,.85),(3,5,8),(.54,.59,.64)) if p!=BASE]
METRICS=['stop','yaw','leg','wheel','gyro','tilt']
ALL=METRICS+['leg_worst','wheel_worst','gyro_worst','peak','worst_stop']

def losses(rows):
    data=np.asarray(rows,dtype=float)
    if (data.ndim!=2 or not data.size or not np.isfinite(data).all() or np.any(data<0) or
        np.any(data[0]<=0)):raise ValueError('score matrix')
    return (data/data[0]).mean(1)
def choose(rows):return int(losses(rows).argmin())

def tune(m,names,cfg):
    mu,tc,arm=cfg
    wheels=wheel_ids(m,names)
    hip=np.array([m.joint(k).dofadr[0] for k in names[:4]])
    require(cfg in GRID and m.geom_friction[0,0]==.5 and np.all(m.geom_friction[wheels,0]==.7)
            and np.all(m.dof_armature[hip]==.59) and np.all(m.geom_solref[np.r_[0,wheels],0]==.005)
            and m.opt.timestep==.0005,'physical baseline')
    m.geom_friction[wheels,0]=mu
    m.geom_solref[np.r_[0,wheels],0]=tc*.001
    m.dof_armature[hip]=arm
    if arm!=BASE[2]:free.mj.mj_setConst(m,free.mj.MjData(m))

def rollout(args,seed,cfg):
    original=phase.independent
    alter=phase.alter
    def setup(*values):
        r=original(*values)
        prior.install(r,seed,'full')
        m=r.world.model
        require(m.opt.timestep==.0005 and np.all(m.dof_armature[r.world.vi[:4]]==cfg[2]),'hip')
        return r
    def modify(m,params):
        alter(m,params)
        if m.opt.timestep==.0005:tune(m,args['names'],cfg)
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',setup),patch.object(phase,'alter',modify):
        return base.integrate(**args,slot=0,ordinal=0)

def run(job):
    out,key,args,seed,i=job
    z=rollout(args,seed,GRID[i])
    ref=free.original(key,'full')
    for k in ['axes','tick','t','switch']+(['x','mit','vxy','loads_N'] if i==0 else []):
        np.testing.assert_array_equal(z[k],ref[k])
    f=out/(key+'_'+str(i).zfill(2)+'.npz')
    with f.open('xb') as io:np.savez_compressed(io,**z)
    print(key,i,sha(f)[:10],flush=True)
    return f.name,sha(f)

def group(out,keys,n):
    tasks=[]
    for k,raw,args,events in free.source(keys):
        seed=prior.inputs(k if k in DEV else 'D1',raw,args)
        tasks.extend((out,k,args,seed,i) for i in range(len(GRID)))
    with ProcessPoolExecutor(n) as workers:return dict(workers.map(run,tasks))

def score_group(out,keys,hashes):
    runs=[];stops=[]
    for key,raw,args,events in free.source(keys):
        it,imu=raw['raw_imu_send_ns'],raw['raw_imu']
        for i,(mu,tc,arm) in enumerate(GRID):
            f=out/(key+'_'+str(i).zfill(2)+'.npz')
            digest=sha(f)
            require(digest==hashes[f.name],'trajectory changed')
            with np.load(f) as data:z=dict(data)
            meta=dict(series=key,trial=i,mu=mu,tc_ms=tc,hip=arm)
            y=score.aligned(raw,z)
            scores,_=score.by_time(z,y,meta)
            total=next(r for r in scores if r['window']=='total')
            errors=[]
            for name,at in events.items():
                edges=at+np.array([0,400])*MS
                use=slice(it.searchsorted(at)-1,it.searchsorted(edges[-1])+1)
                real=turns.angles(it[use],imu[use,6:10],edges)[0]
                sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],edges)[0]
                errors.append(abs(sim-real))
                stops.append(dict(**meta,event=name,real=real,sim=sim,error=sim-real,abs_error=abs(sim-real)))
            runs.append(dict(**total,stop=np.mean(errors),worst_stop=max(errors),source='接触/'+f.name,digest=digest))
    return runs,stops

def select(rows):
    values=[]
    for i,config in enumerate(GRID):
        chosen=[r for r in rows if r['trial']==i]
        require([r['series'] for r in chosen]==list(DEV),'training only')
        values.append([float(np.mean([r[k] for r in chosen])) for k in METRICS])
    return choose(values),[dict(trial=i,loss=float(v),**dict(zip(METRICS,values[i]))) for i,v in enumerate(losses(values))]

def pins():
    return {p.name:sha(p) for p in (HERE/'接触计划.md',Path(__file__),Path(free.__file__),Path(prior.__file__),
               Path(score.__file__),Path(phase.__file__),Path(base.__file__))}

def execute(out,n):
    out.mkdir()
    cfg=pins()
    write(out/'设计.json',dict(pins=cfg,params=GRID,metrics=METRICS,reference=free.REF,device=False,authorized=False))
    c=group(out,DEV,n)
    runs,events=score_group(out,DEV,c)
    i,ranking=select(runs)
    table(out,'选择',ranking)
    write(out/'冻结.json',dict(training=c,choice=i,plan=sha(out/'设计.json'),score=sha(out/'选择.csv')))
    pin=sha(out/'冻结.json')
    print('C locked',i,GRID[i],pin,flush=True)
    d=group(out,CHECK,n)
    require(pin==sha(out/'冻结.json') and cfg==pins(),'changed setup')
    write(out/'复验.json',dict(check=d,frozen=pin))

def check(out,dest):
    c=load(out/'冻结.json')
    d=load(out/'复验.json')
    require(sha(out/'冻结.json')==d['frozen'] and load(out/'设计.json')['pins']==pins()
            and c['plan']==sha(out/'设计.json') and c['score']==sha(out/'选择.csv'),'design')
    runs,events=score_group(out,DEV,c['training'])
    selected,ranking=select(runs)
    require(c['choice']==selected,'selection')
    rt,et=score_group(out,CHECK,d['check'])
    dest.mkdir()
    table(dest,'排序',ranking)
    require(sha(dest/'排序.csv')==c['score'],'ranking')
    table(dest,'整段',runs+rt)
    table(dest,'停车',events+et)
    pairs=[]
    for r in runs+rt:
        b,=[z for z in runs+rt if z['series']==r['series'] and z['trial']==0]
        delta={k:r[k]-b[k] for k in ALL}
        pairs.append(dict(series=r['series'],trial=r['trial'],selected=int(r['trial']==selected),
                      regressions=sum(v>1e-10 for v in delta.values()),**delta))
    table(dest,'变化',pairs)
    print('selected',selected,GRID[selected],'worse metrics',sum(r['regressions'] for r in pairs if r['selected']))

if __name__=='__main__':
    if sys.argv[1]=='run':execute(Path(sys.argv[2]),int(sys.argv[3]))
    else:check(Path(sys.argv[2]),Path(sys.argv[3]))
