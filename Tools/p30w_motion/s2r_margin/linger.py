"""Fixed historical fork at the last nonzero control, then exactly 6 seconds of zero.
Offline only. No task release or acceptance is attempted during a forced hold.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_mission import branch
from s2r_mission.branch import m,sim,g,csv_out,read,require
from . import control,reserve,experiment

ARMS={'base':0,'both':0,'late':0,'late40':2,'late100':5}
HOLD=300


def output(w):return np.r_[w.data.qpos[:7],w.data.qvel[:6]]


def task(job):
    o,scene,r,out=job
    site=r['site'];file=o/r['path']
    require(m.sha(file)==r['trace'],'input')
    with np.load(file) as z:
        x={k:z[k] for k in ['plant','observations','warm','mit','command']}
    tasks=m.load(file.with_name('review.json'))['tasks']
    command=x['command'];ob=x['observations']
    spans=np.flatnonzero(np.diff(np.r_[0,(abs(command).max(1)<=1.e-10),0])).reshape(-1,2)
    if r['review_ms']:
        veto=int(r['review_ms'])//20
        (k,last),=[(a,b) for a,b in spans if a<=veto<b]
    else:
        # Existing baseline success. Select the longest stop, not a policy outcome.
        k,last=max([(a,b) for a,b in spans if a>0],key=lambda z:z[1]-z[0])
    horizon=min(HOLD,last-k)
    require(k>10 and horizon>=25,'interval')
    _,goal,h,_=tasks[int(ob[k,1])]
    def verify(w,j,mit):
        ref=x['warm'][j+160] if j<0 else x['plant'][j,:13]
        require(np.array_equal(output(w),ref) and (j<0 or np.array_equal(mit,x['mit'][j])),site+' replay '+str(j))
    results=[];curves=[];store={}
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(
        g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'):
        w,p=sim.setup(scene,'DW','sr9')
        branch.hook(w)
        for j in range(-160,k-1):
            mit,hit=p.step(w,command[j] if j>=0 else np.zeros(3))
            require(not hit,'prefix collision')
            verify(w,j,mit)
        for arm,delay in ARMS.items():
            def install(u):
                raw=u.actor.step
                cls=m.watch.Bounded if arm=='base' else control.Guard if arm=='both' else reserve.Reserve
                hld=cls('ramp')
                def step(omega,down,q,v,cmd):
                    mit=raw(omega,down,q,v,cmd)
                    if arm.startswith('late'):
                        pos=history[-delay-1]
                        hld.observe(*pos,goal,h)
                    return hld.apply(cmd,q[-4:],v[-4:],mit)
                u.actor.step=step
            history=list(ob[k-1-delay:k-1,2:5])
            with patch.object(branch,'hook',install):u,probe=branch.duplicate(w,p)
            poses=[];orders=[];sensed=[];watch=m.watch.Watch();gate=m.watch.GeometryGate(scene)
            first=None
            for i in range(-1,HOLD):
                j=i+k
                x1,y1,theta,_=sim.packet(u)
                history.append((x1,y1,sim.gc.heading(sim.instant(x1,y1,theta))))
                mit,hit=probe.step(u,command[j] if i<0 else np.zeros(3))
                require(not hit and not hasattr(probe,'issue'),'contact')
                if i<0 or (arm=='base' and i<horizon):verify(u,j,mit)
                if i<0:continue
                poses.append(output(u));orders.append(mit);sensed.append(sim.packet(u)[:3])
                pair=None
                t=int(j+1)*20
                if i and i%5==0 and not watch.fault:
                    depth=m.watch.render(scene,t-100,poses[i-5][:7],seed=871)
                    pair=m.watch.observe(t,gate,depth,sensed[i-5])
                fault=watch.update(t,True,pair)
                if fault and first is None:
                    require(fault in ('displacement','rotation'),'unexpected watch fault '+fault)
                    first=i*20
            a=np.array(poses);orders=np.array(orders)
            store[arm]=a;store[arm+'_mit']=orders
            dist=np.linalg.norm(a[:,:2]-a[0,:2],axis=1)*1000
            drift=np.degrees([sim.gc.wrap(sim.gc.heading(q)-sim.gc.heading(a[0])) for q in a])
            err=np.degrees([sim.gc.wrap(h-sim.gc.heading(q)) for q in a])
            gap=np.linalg.norm(a[:,:2]-np.array(goal),axis=1)*1000
            for i in range(0,HOLD,5):
                curves.append(dict(site=site,arm=arm,at_ms=i*20,travel_mm=dist[i],rotation_deg=drift[i],
                                   heading_error_deg=err[i],target_mm=gap[i],peak_nm=abs(orders[i,-4:,2]).max()))
            results.append(dict(site=site,arm=arm,source=r['trace'],fork_tick=k,observed_ticks=horizon,
                prior_steps=k+160,at_fork_mm=gap[0],delay_ms=20*delay,first_ms=first,reason=watch.fault or 'none',
                max_deg=abs(drift).max(),max_mm=dist.max(),at_1500_deg=err[75],at_1500_mm=dist[75],
                final_deg=err[-1],final_mm=dist[-1],end_error_mm=gap[-1],spin=np.linalg.norm(a[-25:,10:13],axis=1).max(),
                speed=np.linalg.norm(a[-25:,7:9],axis=1).max(),peak_nm=abs(orders[:,-4:,2]).max()))
    with (out/(site+'.npz')).open('xb') as f:np.savez_compressed(f,**store)
    print(site,[(a['arm'],a['reason'],round(a['final_deg'],2)) for a in results],flush=True)
    return results,curves


def main(o,out,n):
    src=o/experiment.HISTORY
    maps=m.load(src/'任务/地图.json')
    rows={r['site']:r for r in read(src/'核验/任务.csv') if r['model']=='sr9' and r['method']=='base'}
    jobs=[(o,maps[s],rows[s],out) for s in experiment.PROBES]
    out.mkdir()
    with ProcessPoolExecutor(n) as pool:allruns=list(pool.map(task,jobs))
    for j,k in enumerate(('同起点','过程')):csv_out(out/(k+'.csv'),[r for v in allruns for r in v[j]])

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
