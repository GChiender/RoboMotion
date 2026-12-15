"""Closed-loop simulator at a preserved fork, then zero commands on all arms."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_arrival import drift
from s2r_frontier.surface import sample
from s2r_margin.linger import output
from s2r_mission import branch
from s2r_mission.branch import g,m,sim,csv_out,read,require

LENGTH=220
CASES={'dry':(None,0),'mu04':(.04,100),'mu02':(.02,50)}
ARMS=('active','common','remove','frozen')
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_arrival/drift/traction.md'

def trial(job):
    scene,row,src,out=job
    site=row['site']; f=src/row['path']
    require(m.sha(f)==row['trace'],'trace')
    with np.load(f) as z:
        mit0=z['mit'];obs=z['observations'];control=z['command'];truth=z['plant'];warm=z['warm']
    tasks=m.load(f.with_name('review.json'))['tasks']
    k=int(row['first_ms'])//20;cut=k+10
    start=int(np.flatnonzero(abs(control[:k]).max(1)>1e-10)[-1]+1)
    require(start>0 and k<cut and not control[start:cut].any(),'zero')
    require((mit0[k:cut,-4,2]!=mit0[k:cut,-3,2]).all(),'active')
    _,goal,heading,_=tasks[int(obs[k,1])]
    def verify(u,j,mit):
        ref=warm[j+160] if j<0 else truth[j,:13]
        require(np.array_equal(output(u),ref) and (j<0 or np.array_equal(mit,mit0[j])),site+' replay '+str(j))
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(
         g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'):
        w,p=sim.setup(scene,'DW','sr9')
        def install(u,prefix):
            actor=u.actor.step
            ctl=drift.controller(32,0,3.5,2)('ramp')
            # Refill the 100 ms XY queue on the fork. The previous command is nonzero
            # and therefore invalidates the old braking state on the fork's first tick.
            if not prefix:ctl.xy.extend(map(tuple,obs[start-6:start-1,2:4]))
            def step(omega,down,q,v,cmd):
                raw=actor(omega,down,q,v,cmd)
                if j<0:
                    return raw if u.steps<80 else m.watch.Bounded.apply(ctl,cmd,q[-4:],v[-4:],raw)
                if prefix:
                    _,xy,theta,_=tasks[int(obs[j,1])]
                    ctl.observe(*obs[j,2:5],xy,theta)
                    return ctl.apply(cmd,q[-4:],v[-4:],raw)
                ctl.observe(*reported,goal,heading)
                adjusted=ctl.apply(cmd,q[-4:],v[-4:],raw)
                if j>=cut and arm in ('common','remove'):
                    ref=ctl.effort if arm=='common' else np.zeros(4)
                    decay[:]+=np.clip(ref-decay,-.12,.12)
                    adjusted=adjusted.copy()
                    adjusted[-4:,2]=decay
                sensor.append([*reported,*q[-4:],*v[-4:],*cmd])
                return adjusted
            u.actor.step=step
        install(w,True)
        for j in range(-160,start-1):
            cmd=control[j] if j>=0 else np.zeros(3)
            mit,hit=p.step(w,cmd)
            require(not hit and not hasattr(p,'issue'),'original contact')
            verify(w,j,mit)
        rawstep=g.mj.mj_step
        def meter(model,data):
            rawstep(model,data)
            clock.append(data.qvel[:6].copy())
        records={}
        for arm in ARMS:
            for case,(coef,length) in CASES.items():
                with patch.object(branch,'hook',lambda u:install(u,False)):u,probe=branch.duplicate(w,p)
                pose=[];orders=[];clock=[];sensor=[]
                base=u.model.geom_friction[0,0]
                def mu(x):return coef if ice else g.mu(x)
                with patch.object(g.hold_plant,'mu',mu),patch.object(g.mj,'mj_step',meter):
                    for j in range(start-1,cut+LENGTH):
                        reported=sample(u)
                        if j==cut:
                            fixed=reported[2]
                            decay=orders[-1][-4:,2].copy()
                        if j>=cut and arm=='frozen':reported=(*reported[:2],fixed)
                        ice=cut<=j<cut+length
                        u.model.geom_friction[0,0]=coef if ice else base
                        mit,hit=probe.step(u,control[j] if j<start else np.zeros(3))
                        require(not hit and not hasattr(probe,'issue'),'contact change')
                        if j<cut:verify(u,j,mit)
                        pose.append(output(u));orders.append(mit)
                v=np.array(clock).reshape(len(pose),40,6)
                peaks=np.column_stack([np.linalg.norm(v[:,:,:2],axis=2).max(1),np.linalg.norm(v[:,:,3:],axis=2).max(1)])
                for name,array in [('pose',pose),('mit',orders),('sensor',sensor),('peak',peaks),('mu',probe.mu),('load',probe.load)]:
                    records[f'{arm}_{case}_{name}']=np.asarray(array)
    file=out/(site+'.npz')
    with file.open('xb') as f0:np.savez_compressed(f0,**records)
    print('matched',site,start,k,cut,flush=True)
    return dict(site=site,start=start,first=k,cut=cut,source=row['trace'],file=m.sha(file))

def main(src,out):
    rows=[r for r in read(src.with_suffix('.csv')) if r['threshold']=='3.5']
    require(len(rows)==3 and all(r['strict']=='1' for r in rows),'not verified')
    maps=m.load(src/'K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    out.mkdir()
    m.write(out/'index.json',dict(code=m.sha(Path(__file__)),hold=m.sha(Path(drift.__file__)),plan=m.sha(PLAN),
            archive=m.sha(src.with_suffix('.csv')),length=LENGTH,cases=CASES,arms=ARMS))
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(trial,[(maps[r['site']],r,src,out)for r in rows]))
    csv_out(out/'fork.csv',results)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
