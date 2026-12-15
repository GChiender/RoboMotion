"""Reproduce K05, fork before the first zero tick and keep all subsequent commands zero."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_mission import branch
from s2r_mission.branch import sim,g,m,require,read,csv_out
from s2r_arrival import pulse,drift
from s2r_frontier.surface import sample
from s2r_margin.linger import output
from . import stop_hold,stop_posture

ROOT=g.ROOT/'unit_tests/task_p30w_s2r_recovery/stop'
CASES={'dry':(None,0),'mu02':(.02,50),'mu04':(.04,100),'mu02b':(.02,100),
       'mu05':(.05,100),'mu06':(.06,100),'mu08':(.08,100),'mu12':(.12,100)}
ARMS={'pulse':pulse.controller,'early':stop_hold.controller}
TEST={'hip':stop_posture.posture,'both':lambda:stop_posture.posture(True),'release':lambda:stop_posture.posture(True,True)}
FINAL={'pulse':pulse.controller,'support':lambda:stop_posture.posture(strong=True),'unwind':lambda:stop_posture.posture(release=True,strong=True)}
LENGTH=220

def one(job):
    scene,r,src,dest,mode=job
    cases,arms,length_ticks=design(mode)
    site=r['site']
    f=src/'drift/early'/r['path']
    require(m.sha(f)==r['trace'],'replay source')
    with np.load(f) as z:
        actual,obs,control,truth,warm=(z[k] for k in ('mit','observations','command','plant','warm'))
    tasks=m.load(f.with_name('review.json'))['tasks']
    first=int(r['first_ms'])//20
    start=int(np.flatnonzero(abs(control[:first]).max(1)>1e-10)[-1]+1)
    cut=first+10
    require(start>6 and first-start==22 and not control[start:cut].any(),'reference interval')
    _,goal,target,_=tasks[int(obs[start,1])]
    def validate(u,j,mit):
        expected=warm[j+160] if j<0 else truth[j,:13]
        require(np.array_equal(output(u),expected) and (j<0 or np.array_equal(mit,actual[j])),site+' prefix '+str(j))
    def attach(u):
        raw=u.actor.step
        state=arms[arm]()('ramp')
        state.xy.extend(map(tuple,obs[start-6:start-1,2:4]))
        def step(omega,down,q,v,cmd):
            mit=raw(omega,down,q,v,cmd)
            native.append(mit.copy())
            state.observe(*reported,goal,target)
            out=state.apply(cmd,q[-4:],v[-4:],mit)
            sensors.append([*reported,*q[-4:],*v[-4:],*cmd])
            return out
        u.actor.step=step
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(
         g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'):
        w,p=sim.setup(scene,'DW','sr9')
        actor=w.actor.step
        original=drift.controller(32,0,3.5,2)('ramp')
        def pre(omega,down,q,v,cmd):
            mit=actor(omega,down,q,v,cmd)
            if j<0:
                return mit if w.steps<80 else m.watch.Bounded.apply(original,cmd,q[-4:],v[-4:],mit)
            _,xy,theta,_=tasks[int(obs[j,1])]
            original.observe(*obs[j,2:5],xy,theta)
            return original.apply(cmd,q[-4:],v[-4:],mit)
        w.actor.step=pre
        for j in range(-160,start-1):
            mit,hit=p.step(w,control[j] if j>=0 else np.zeros(3))
            require(not hit and not hasattr(p,'issue'),'replay contact')
            validate(w,j,mit)
        print('prefix',site,start,flush=True)
        mj_step=g.mj.mj_step
        def meter(model,data):
            mj_step(model,data)
            clock.append(data.qvel[:6].copy())
            forces.append(data.qfrc_constraint[:3].copy())
            angles.append(data.qpos[w.qi[:4]])
            torques.append(data.ctrl[w.ai[:4]])
        baseline=next(row for row in read(src/'stress/fork/fork.csv') if row['site']==site)
        reference=src/'stress/fork'/(site+'.npz')
        require(baseline['source']==r['trace'] and m.sha(reference)==baseline['file'],'K05 reference')
        records={}
        with np.load(reference) as old:
            for arm in arms:
                for case,(coef,length) in cases.items():
                    with patch.object(branch,'hook',attach):u,probe=branch.duplicate(w,p)
                    orders=[];poses=[];sensors=[];clock=[];native=[];forces=[];angles=[];torques=[]
                    floor=u.model.geom_friction[0,0]
                    with patch.object(g.hold_plant,'mu',lambda x:coef if ice else g.mu(x)),patch.object(g.mj,'mj_step',meter):
                        for j in range(start-1,cut+length_ticks):
                            reported=sample(u)
                            ice=cut<=j<cut+length
                            u.model.geom_friction[0,0]=coef if ice else floor
                            mit,hit=probe.step(u,control[j] if j<start else np.zeros(3))
                            require(not hit and not hasattr(probe,'issue'),'branch contact')
                            if j<start:validate(u,j,mit)
                            poses.append(output(u));orders.append(mit)
                    v=np.array(clock).reshape(len(poses),40,6)
                    peaks=np.column_stack([np.linalg.norm(v[:,:,:2],axis=2).max(1),np.linalg.norm(v[:,:,3:],axis=2).max(1)])
                    impulses=np.array(forces).reshape(-1,40,3).sum(axis=1)*.0005
                    hips=np.stack([abs(np.array(x).reshape(-1,40,4)).max(axis=1) for x in (angles,torques)],axis=1)
                    require(np.isclose(u.model.body_mass.sum(),57.2697625) and np.allclose(u.model.opt.gravity,[0,0,-9.81]),'world')
                    for field,values in [('pose',poses),('mit',orders),('sensor',sensors),('peak',peaks),('mu',probe.mu),
                                          ('load',probe.load),('effort',probe.effort),('native',native),('impulse',impulses),('hips',hips)]:
                        data=np.asarray(values)
                        key='active_'+case+'_'+field
                        if arm=='pulse' and key in old:
                            require(np.array_equal(old[key],data[:len(old[key])]),site+' K05 '+field)
                        require(np.all(np.isfinite(data)),'invalid state')
                        records[arm+'_'+case+'_'+field]=data
                    print(site,arm,case,flush=True)
    file=dest/(site+'.npz')
    with file.open('xb') as fd:np.savez_compressed(fd,**records)
    return dict(site=site,start=start,first=first,cut=cut,goal=goal,heading=target,source=r['trace'],file=m.sha(file))

def design(mode):
    dry={'dry':CASES['dry']}
    return {'pilot':(dry,ARMS,LENGTH),'pose':(dry,TEST,LENGTH),
            'long':(dry,FINAL,1000),'all':(CASES,FINAL,LENGTH)}[mode]

def run(src,dest,mode):
    require(m.sha(src/'SHA256SUMS')=='41dcdc2c485418f955f950bff547f2b718ca86413b7678e225a5ef32d20d4a52','source')
    cases,arms,length_ticks=design(mode)
    meta=dict(version=mode,cases=cases,arms=list(arms),length=length_ticks,source=m.sha(src/'SHA256SUMS'),
              files={p.name:m.sha(p) for p in [Path(__file__),Path(stop_hold.__file__),Path(stop_posture.__file__),Path(pulse.__file__),
                  Path(g.hold_plant.__file__),Path(branch.__file__),ROOT/'plan.md']})
    maps=m.load(src/'drift/early/K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    rows=[r for r in read(src/'drift/early.csv') if r['threshold']=='3.5']
    require({r['site'] for r in rows}=={'P69','P04','P46'} and len(rows)==3,'sites')
    dest.mkdir()
    m.write(dest/'plan.json',meta)
    with ProcessPoolExecutor(3) as pool:
        entries=list(pool.map(one,[(maps[r['site']],r,src,dest,mode) for r in rows]))
    m.write(dest/'index.json',entries)

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
