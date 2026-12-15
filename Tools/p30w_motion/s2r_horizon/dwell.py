"""Hold the zero command at a common stop, without unlocking the mission graph."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_mission import branch
from s2r_mission.branch import g,m,sim,require,csv_out,read
from .trials import HISTORY
STEPS={'P06':24,'P36':8}
HOLD=300


def window(command,indices,step):
    active=np.max(abs(command),axis=1)>1e-10
    k=int(np.flatnonzero((indices==step-1)&active)[-1])+1
    resumed=np.flatnonzero(active[k:])
    n=int(resumed[0]) if len(resumed) else len(active)-k
    require(n>=25,'zero span')
    return k,n,bool(len(resumed))


def one(job):
    o,scene,out,r,method=job
    site=r['site'];step=STEPS[site]
    path=o/r['path']
    require(m.sha(path)==r['trace'],'input')
    with np.load(path) as z:hist={k:z[k] for k in ('warm','plant','mit','observations','command')}
    with np.load(path.parent.parent/'monitor.npz') as z:
        depths={int(a[0]):d for a,d in zip(z['stamps'],z['depth'],strict=True)}
    log=m.load(path.with_name('review.json'))
    h=log['tasks'][step-1][2]
    cmd=hist['command']
    start,n,resume=window(cmd,hist['observations'][:,1],step)
    prefix=min(n,HOLD)
    watch=m.watch
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'):
        w,p=sim.setup(scene,'DW','sr9')
        branch.hook(w)
        poses=[];mit_log=[];records=[];checked=0;first=None
        sensor=watch.Watch()
        align=watch.GeometryGate(scene)
        packet={}
        for k in range(-160,start+HOLD):
            u=cmd[k] if 0<=k<start else np.zeros(3)
            mit,hit=p.step(w,u)
            body=np.r_[w.data.qpos[:7],w.data.qvel[:6]]
            require(not hit and np.isfinite(body).all(),'invalid state')
            if k<start+prefix:
                pose=hist['warm'][k+160] if k<0 else hist['plant'][k,:13]
                require(np.array_equal(body,pose) and (k<0 or np.array_equal(mit,hist['mit'][k])),'history')
            if k<start:continue
            j=k-start
            t=20*(k+1)
            poses.append(body)
            mit_log.append(mit)
            packet[j]=sim.packet(w)[:3]
            pair=None
            if j and j%5==0 and sensor.fault is None:
                source=poses[j-5]
                depth=watch.render(scene,t-100,source[:7],seed=871)
                pair=watch.observe(t,align,depth,packet[j-5])
                if j<prefix:
                    require(np.array_equal(depths[t],depth['depth_mm']),'frame')
                    checked+=1
            reason=sensor.update(t,True,pair)
            if reason and first is None:first=j
            if j%5==0:
                distance=np.linalg.norm(body[:2]-poses[0][:2])*1000
                angle=np.degrees(sim.gc.wrap(h-sim.gc.heading(body)))
                records.append(dict(site=site,method=method,step=step,at_ms=t,elapsed_ms=j*20,
                    history=int(j<prefix),truth_mm=distance,heading_error_deg=angle,
                    estimated_mm=None if pair is None else sensor.distance*1000,
                    bound_mm=None if pair is None else sensor.upper*1000,
                    bound_deg=None if pair is None else sensor.yaw,veto=reason or ''))
        if site=='P36' and method=='prior':
            require(first is not None and (start+1+first)*20==int(r['drift_alarm']),'alarm')
        require(checked>=10,'insufficient depth')
        f=out/(site+'_'+method+'.npz')
        with f.open('xb') as fp:np.savez_compressed(fp,pose=poses,mit=mit_log)
        alarm=next((a for a in records if a['veto']),{})
        result=dict(site=site,method=method,step=step,history_path=r['path'],trace=r['trace'],
            start_ms=start*20,monitor_start_ms=(start+1)*20,from_zero_to_resume_ms=n*20 if resume else None,
            verified_ticks=start+prefix+160,verified_frames=checked,zero_ticks=prefix,alarm_ms=alarm.get('elapsed_ms'),
            alarm_type=alarm.get('veto',''),within_original=alarm.get('history'),alarm_distance_mm=alarm.get('truth_mm'),
            alarm_estimate_mm=alarm.get('estimated_mm'),alarm_bound_mm=alarm.get('bound_mm'),
            yaw_start_deg=records[0]['heading_error_deg'],at4s_mm=records[40]['truth_mm'],at5900_mm=records[-1]['truth_mm'],
            history_last_mm=np.linalg.norm(poses[prefix-1][:2]-poses[0][:2])*1000,sha256=m.sha(f))
        return result,records


def main(o,out):
    src=o/HISTORY
    maps=m.load(src/'闭环/地图.json')
    existing=read(src/'复核/任务.csv')
    data=[(r,'base' if r['method']=='base' else 'prior') for r in existing if r['model']=='sr9' and r['site'] in STEPS]
    data+=[(r,r['kind']) for r in read(src/'干预截断/截断.csv') if r['site']=='P06']
    require(len(data)==6,'data')
    out.mkdir()
    with ProcessPoolExecutor(5) as pool:rows=list(pool.map(one,[(o,maps[r['site']],out,r,k) for r,k in data]))
    csv_out(out/'停车.csv',[r for r,_ in rows])
    csv_out(out/'过程.csv',[r for _,records in rows for r in records])
    m.write(out/'来源.json',dict(plan=m.sha(g.ROOT/'unit_tests/task_p30w_s2r_horizon/main/dwell.md'),
        code=m.sha(Path(__file__)),source=m.sha(src/'SHA256SUMS'),ticks=HOLD))
    print('verified',sum(r['verified_ticks'] for r,_ in rows),sum(r['verified_frames'] for r,_ in rows))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
