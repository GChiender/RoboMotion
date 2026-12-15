"""Frozen SE2 free runs with a change only to the contact model. All scores use original board time."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import sys
from s2r_prefix import score,turns
from s2r_response import cycle_math as cm
from . import grip,slip,slip_replay as geom,stride
from .stride import HERE,free,phase,base,contact,DEV,CHECK,MS,sha,require,table,load,write

def label(key,lead,i):return f'{key}_{lead}_{i:02d}.npz'

def rollout(job):
    dest,key,lead,a,p,plan,i,verified=job
    phase.WORK=base.policy_clock.WORK=HERE
    ratio,mu=grip.parameters(i)
    original=phase.alter
    engines=[]
    def install(m,par):
        original(m,par)
        if m.opt.timestep!=.0005:return
        ids=base.wheel_ids(m,a['names'])
        require(m.opt.impratio==100. and m.opt.cone==1 and m.opt.noslip_iterations==0 and
                m.geom_friction[0,0]==.5 and np.all(m.geom_friction[ids,0]==.7),'baseline')
        m.opt.impratio=ratio
        m.geom_friction[ids,0]=mu
        engines.append(m)
    main=stride.runner
    holds=[]
    def prep(*args):
        r=main(*args)
        holds.append(r)
        return r
    with patch.object(phase,'alter',install),patch.object(stride,'runner',prep):
        z=stride.simulate(a,p,plan,lead,'plain',(0.,0.))
    r,=holds
    m,=engines
    require(r.world.model is m and m.opt.impratio==ratio,'live model')
    if i==0:
        f=HERE/'连续'/label(key,lead,0)
        require(sha(f)==verified,'reference')
        with np.load(f) as data:
            for k in z:np.testing.assert_array_equal(z[k],data[k])
    _,v,_=geom.kinematics(r.world,z['axes'],z['x'])
    z['pair']=slip.pair_bound(v['centre'],v['edge'])
    path=dest/label(key,lead,i)
    with path.open('xb') as fd:np.savez_compressed(fd,**z)
    print(path.name,round(np.median(z['pair']),6),flush=True)
    return path.name,sha(path)

def group(dest,keys,n):
    phase.WORK=base.policy_clock.WORK=HERE
    jobs=[]
    hashes=load(HERE/'连续/回执.json')['files']
    for k,raw,a,_ in free.source(keys):
        for lead in ((0,) if keys==DEV else (0,1750)):
            p,plan,meta=stride.seed_plan(k,raw,a,lead)
            jobs.extend((dest,k,lead,a,p,plan,i,hashes[label(k,lead,0)]) for i in range(len(grip.GRID)))
    with ProcessPoolExecutor(n) as pool:return dict(pool.map(rollout,jobs))

def evaluate(folder,keys,hashes):
    phase.WORK=base.policy_clock.WORK=HERE
    runs=[];motors=[];peaks=[];values={};truth={}
    for k,raw,a,ev in free.source(keys):
        obs,walk,_,_=geom.states(raw,dict(t=a['t'],axes=a['names']))
        w=phase.independent(a['cmd'],a['t'],base.old.LAG,a['params']).world
        _,v,_=geom.kinematics(w,a['names'],obs)
        truth[k]=slip.pair_bound(v['centre'],v['edge'])[walk]
        if keys==CHECK:bounds,tags=turns.segments(raw,a)
        for lead in ((0,) if keys==DEV else (0,1750)):
            for i,(ratio,mu) in enumerate(grip.GRID):
                f=folder/label(k,lead,i)
                h=sha(f)
                require(h==hashes[f.name],'trace')
                with np.load(f) as z:z=dict(z)
                np.testing.assert_array_equal(z['t'],a['t'])
                np.testing.assert_array_equal(z['axes'],a['names'])
                meta=dict(series=k,lead=lead,trial=i,ratio=ratio,mu=mu)
                y=score.aligned(raw,z)
                metrics,ax=score.by_time(z,y,meta)
                row,=[r for r in metrics if r['window']=='total']
                motors.extend(r for r in ax if r['window']=='total')
                stop=[]
                for at in ev.values():
                    cut=at+np.array([0,400])*MS
                    it=raw['raw_imu_send_ns']
                    sl=slice(it.searchsorted(at)-1,it.searchsorted(cut[-1])+1)
                    real=turns.angles(it[sl],raw['raw_imu'][sl,6:10],cut)[0]
                    sim=turns.angles(a['t'],z['x'][:,[4,5,6,3]],cut)[0]
                    stop.append(abs(sim-real))
                pair=z['pair'][walk]
                values.setdefault((i,lead),{})[k]=pair
                take=np.arange(len(a['t']))*2+lead//10
                loads=z['loads_N'][take][walk]
                weighted_slip=np.sqrt(z['slip_sq'][take][walk].sum()/loads.sum())
                runs.append(dict(**row,stop=np.mean(stop),worst_stop=max(stop),walk_n=len(pair),
                         real_bound=np.median(truth[k]),sim_bound=np.median(pair),sim_p95=np.quantile(pair,.95),
                         two_loaded=((loads>10).sum(axis=1)>=2).sum(),weighted_slip=weighted_slip,
                         low_body=z['body'][:,2].min(),source='阻抗/'+f.name,digest=h))
                if keys==CHECK:
                    for j,(event,stage) in enumerate(tags):
                        if stage!='active':continue
                        mask=(a['t']>=bounds[j]+1500*MS)&(a['t']<bounds[j+1]-1500*MS)
                        real=y['actual'][mask,:12];sim=y['sim'][mask,:12]
                        hz=cm.peak(real);actual=cm.peak(sim)
                        peaks.append(dict(**meta,event=event,real=hz,sim=actual,delta=actual-hz,
                            phase_mse=cm.split(real,sim)[7].mean(),**(cm.drift(real,sim,hz) or {})))
    rank=[]
    if keys==DEV:
        target=grip.pool(truth)
        obs=[dict(subject=i,error=grip.pool(values[i,0])) for i in range(len(grip.GRID))]
        chosen=grip.nearest(obs,target)
        whole=[]
        for i in range(len(grip.GRID)):
            rows=[r for r in runs if r['trial']==i]
            require([r['series'] for r in rows]==list(DEV),'C only')
            whole.append([np.mean([r[s] for r in rows]) for s in contact.METRICS])
        for i,loss in enumerate(contact.losses(whole)):
            rank.append(dict(trial=i,ratio=grip.GRID[i][0],mu=grip.GRID[i][1],loss=loss,
                  sim_bound=obs[i]['error'],real_bound=target,by_bound=int(i==chosen),
                  by_motion=int(i==contact.choose(whole)),**dict(zip(contact.METRICS,whole[i]))))
    return runs,motors,peaks,rank

def pins():
    return {f.name:sha(f) for f in [HERE/'轮地计划.md',HERE/'连续/回执.json',
          *[Path(o.__file__) for o in (grip,geom,slip,stride,score,cm)],Path(__file__)]}
def run(folder,n):
    folder.mkdir()
    write(folder/'设计.json',dict(grid=grip.GRID,inputs=pins(),device=False))
    h1=group(folder,DEV,n)
    rank=evaluate(folder,DEV,h1)[3]
    table(folder,'选择',rank)
    write(folder/'冻结.json',dict(development=h1,choice=[next(v['trial'] for v in rank if v[key]) for key in ('by_bound','by_motion')],
          plan=sha(folder/'设计.json'),scores=sha(folder/'选择.csv')))
    digest=sha(folder/'冻结.json')
    h2=group(folder,CHECK,n)
    require(sha(folder/'冻结.json')==digest,'choice')
    write(folder/'回执.json',dict(files={**h1,**h2},frozen=digest))

def report(folder,out):
    rec=load(folder/'回执.json');meta=load(folder/'冻结.json')
    require(pins()==load(folder/'设计.json')['inputs'] and rec['frozen']==sha(folder/'冻结.json')
            and sha(folder/'设计.json')==meta['plan'] and meta['scores']==sha(folder/'选择.csv'),'history')
    h=rec['files']
    require(len(h)==144 and all(h[k]==v for k,v in meta['development'].items()),'hashes')
    c=evaluate(folder,DEV,h)
    require([next(v['trial'] for v in c[3] if v[k]) for k in ('by_bound','by_motion')]==meta['choice'],'frozen')
    d=evaluate(folder,CHECK,h)
    out.mkdir()
    for tag,left,right in zip(('整段','分轴','步频'),c,d):table(out,tag,left+right)
    print('Scored',meta['choice'],[len(a)+len(b) for a,b in zip(c,d)])

if __name__=='__main__':
    if sys.argv[1]=='run':run(Path(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='report':report(*map(Path,sys.argv[2:]))
    else:raise ValueError('action')
