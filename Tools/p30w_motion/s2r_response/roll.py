"""Run the actual frozen policy on the original SE2 sequence, never sample posterior observations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_pivot import free,contact
from s2r_pivot.free import base,phase,prior,DEV,CHECK,MS,mj,sha,require
from s2r_prefix import score,turns
from s2r_sweep.clock_review import table
from . import params
from .params import BASE,GRID
from .context import HERE,load,write

def attach(m,vi,cfg):
    params.change(m,vi,cfg)
    if cfg!=BASE:mj.mj_setConst(m,mj.MjData(m))

def run(job):
    path,key,args,seed,i=job
    original=phase.independent
    alter=phase.alter
    def prepare(m,p):
        alter(m,p)
        if m.opt.timestep==.0005:
            attach(m,[m.joint(k).dofadr[0] for k in args['names']],GRID[i])
    def startup(*values):
        r=original(*values)
        prior.install(r,seed,'full')
        w=r.world
        a,b,c=GRID[i]
        require(np.all(w.model.dof_armature[w.vi]==np.repeat([.59,a,a,b],4)) and
                np.all(w.model.dof_frictionloss[w.vi[4:12]]==c),'model')
        return r
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',startup),patch.object(phase,'alter',prepare):
        z=base.integrate(**args,slot=0,ordinal=0)
    if not i:
        reference=free.original(key,'full')
        for k in z:np.testing.assert_array_equal(z[k],reference[k])
    file=path/f'{key}_{i:02d}.npz'
    with file.open('xb') as f:np.savez_compressed(f,**z)
    print(key,i,sha(file)[:10],flush=True)
    return file.name,sha(file)

def trials(path,keys,n):
    tasks=[]
    for k,raw,args,ev in free.source(keys):
        seed=prior.inputs('D1' if k=='D12' else k,raw,args)
        tasks.extend((path,k,args,seed,i) for i in range(len(GRID)))
    with ProcessPoolExecutor(n) as pool:return dict(pool.map(run,tasks))

def measure(path,keys,hashes):
    rows=[];axes=[];stops=[]
    for k,raw,args,ev in free.source(keys):
        it,imu=raw['raw_imu_send_ns'],raw['raw_imu']
        for i,(leg,wheel,drag) in enumerate(GRID):
            f=path/f'{k}_{i:02d}.npz'
            h=sha(f)
            require(h==hashes[f.name],'corrupted')
            with np.load(f) as src:z=dict(src)
            np.testing.assert_array_equal(z['axes'],args['names'])
            np.testing.assert_array_equal(z['t'],args['t'])
            tag=dict(series=k,trial=i,leg_rotor=leg,wheel_rotor=wheel,friction=drag)
            y=score.aligned(raw,z)
            bytime,ax=score.by_time(z,y,tag)
            axes.extend(r for r in ax if r['window']=='total')
            total,=[r for r in bytime if r['window']=='total']
            errors=[]
            for name,at in ev.items():
                edges=at+np.array([0,400])*MS
                use=slice(it.searchsorted(at)-1,it.searchsorted(edges[-1])+1)
                real=turns.angles(it[use],imu[use,6:10],edges)[0]
                sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],edges)[0]
                errors.append(abs(sim-real))
                stops.append(dict(**tag,event=name,real=real,sim=sim,error=sim-real,abs_error=abs(sim-real)))
            rows.append(dict(**total,stop=np.mean(errors),worst_stop=max(errors),source='整段/'+f.name,digest=h))
    return rows,axes,stops

def pins():
    return {p.name:sha(p) for p in [HERE/'plan.md',Path(__file__),
        *[Path(mod.__file__) for mod in [free,contact,params,phase,base,prior,score,turns]]]}

def execute(out,n):
    out.mkdir()
    write(out/'设计.json',dict(inputs=pins(),grid=GRID,ref=free.REF,device=False))
    c=trials(out,DEV,n)
    rows,_,_=measure(out,DEV,c)
    i,ranking=contact.select(rows)
    table(out,'选择',ranking)
    write(out/'冻结.json',dict(c=c,choice=i,plan=sha(out/'设计.json'),scores=sha(out/'选择.csv')))
    h=sha(out/'冻结.json')
    print('C locked',i,GRID[i],h,flush=True)
    d=trials(out,CHECK,n)
    require(h==sha(out/'冻结.json') and load(out/'设计.json')['inputs']==pins(),'selection changed')
    write(out/'已复核.json',dict(d=d,frozen=h))

def verify(path,dest):
    design=load(path/'设计.json')
    c=load(path/'冻结.json')
    d=load(path/'已复核.json')
    require(d['frozen']==sha(path/'冻结.json') and c['plan']==sha(path/'设计.json') and
        design['inputs']==pins() and c['scores']==sha(path/'选择.csv'),'sources')
    rows,axes,stops=measure(path,DEV,c['c'])
    i,ranking=contact.select(rows)
    dest.mkdir()
    table(dest,'排序',ranking)
    require(i==c['choice'] and sha(dest/'排序.csv')==c['scores'],'selected')
    new,aj,sj=measure(path,CHECK,d['d'])
    for name,output in [('轨迹',rows+new),('关节',axes+aj),('切换',stops+sj)]:table(dest,name,output)
    print('free',i,GRID[i],len(rows+new),len(axes+aj),len(stops+sj))

if __name__=='__main__':
    if sys.argv[1]=='run':execute(Path(sys.argv[2]),int(sys.argv[3]))
    else:verify(Path(sys.argv[2]),Path(sys.argv[3]))
