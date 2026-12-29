"""Separate the effect of rounding the first and second pulses, including contact timing."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,sys
from measure import ROOT,tl,sim,rows
from preflight import contract,Transfer,World
from check_grid import warm
from restart_map import yaw

def trace(v,mu):
    w=warm(mu,[],Transfer)
    wheels=sim.cd.map_geom(w.model)
    ticks=len(v)*40
    d=dict(contacts=np.zeros((ticks,4),int),normal=np.zeros((ticks,4)),qvel=np.empty((ticks,w.model.nv)),
           base=np.empty((ticks,7)),drive=np.empty((len(v),16,6)),gyro=np.empty((len(v),3)),yaw=np.empty(len(v)))
    origin=w.tick
    force=np.zeros(6)
    def tap(m,s):
        idx=w.tick-origin-1
        d['qvel'][idx]=s.qvel
        d['base'][idx]=s.qpos[:7]
        for j in range(s.ncon):
            c=s.contact[j]
            if c.efc_address<0:continue
            wheel=wheels[next(k for k in c.geom if k in wheels)][0]
            d['contacts'][idx,wheel]+=1
            sim.mj.mj_contactForce(m,s,j,force)
            d['normal'][idx,wheel]+=force[0]
    w.contact_callback=tap
    for k,u in enumerate(v):
        d['yaw'][k]=yaw(w.data);d['gyro'][k]=w.gyro
        d['drive'][k]=w.step((0.,0.,u))
    assert not w.saturation.any()
    return d

def example(args):
    i,mu,path=args
    c=contract.PLAN[i]
    raw=contract.source(c)
    v=contract.shape(raw)
    shadow=contract.rep.encode(v,'float32')
    np.testing.assert_array_equal(contract.require(c,raw,shadow),v)
    start=len(v)-93-c['n']
    base=trace(v,mu)
    target=np.r_[v[:start],shadow[start:]]
    prior=np.r_[shadow[:start],v[start:]]
    def final(d):
        y=np.degrees(np.unwrap(d['yaw']))
        return np.median(y[-25:])-y[-93]
    results=[]
    for tag,seq in [('all',shadow),('prior',prior),('target',target)]:
        d=trace(seq,mu)
        a=np.abs(d['drive']-base['drive']).max(axis=(1,2))
        contacts=np.any(d['contacts']!=base['contacts'],axis=1)
        dv=np.abs(d['qvel']-base['qvel']).max(axis=1)
        def first(mask):return int(np.flatnonzero(mask)[0])if any(mask)else None
        k=first(contacts)
        if tag=='all':
            diff=first(dv>1.e-4)
            p=diff if diff is not None else k
            if p is None:p=start*40
            sub=slice(max(0,p-80),p+121)
            tl.table(path/f'{i}_timing.csv',[dict(tick=j,relative_ms=.5*(j-p),max_drive=a[j//40],max_qvel=dv[j],**{f'{key}_{k}':z for key,x in [('ref',base),('copy',d)]for k,z in enumerate(x['normal'][j])},**{f'n_{key}_{k}':z for key,x in [('ref',base),('copy',d)]for k,z in enumerate(x['contacts'][j])})for j in range(sub.start,sub.stop)])
            np.savez_compressed(path/f'case_{i}.npz',pulse=v,encoded=shadow,**{key+'_'+k:z for key,x in [('ref',base),('copy',d)]for k,z in x.items()})
        results.append(dict(case=i,mu=mu,copy=tag,first_command=start,first_contact=k,first_vel=first(dv>1.e-4),
          first_mit=first(a>1.e-4),cmd_max=abs(v-seq).max(),mit_till_first= None if k is None else a[:1+k//40].max(),peak_mit=a.max(),
          target_shift=final(d)-final(base)))
    return results

if __name__=='__main__':
    path=ROOT/sys.argv[1];path.mkdir(parents=True)
    with ProcessPoolExecutor(3)as p:
        data=[r for g in p.map(example,[(i,.9,path)for i in (7,157,158)])for r in g]
    tl.table(path/'source.csv',data)
    for d in data:print(d['case'],d['copy'],d['first_contact'],d['first_vel'],d['first_mit'],d['target_shift'])
