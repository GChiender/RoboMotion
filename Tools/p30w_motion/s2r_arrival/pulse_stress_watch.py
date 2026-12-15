"""Rerender forced holds. Only the wheel controller heading is faulted, never the independent virtual monitor."""
from pathlib import Path
import sys
import numpy as np
from s2r_drift import watch
from s2r_corridor.mount import mount
from s2r_precision.optics import camera
from s2r_mission.branch import m,sim,read,csv_out,require
from s2r_arrival import pulse_stress as ps


def run(root,src,dest):
    maps=m.load(root/'early/K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    logs=[];events=[]
    with mount(45),camera():
        for trial,folder in [('continuous',root/'fork2'),('pulse',src)]:
            for r in read(folder/'fork.csv'):
                site=r['site'];scene=maps[site]
                idx=int(r['start']);cut=int(r['cut']);first=int(r['first'])
                archive=folder/(site+'.npz')
                require(m.sha(archive)==r['file'],'input')
                original=root/'early'/next(x['path'] for x in read(root/'early.csv') if x['trace']==r['source'])
                require(m.sha(original)==r['source'],'reference')
                with np.load(original.parent.parent/'monitor.npz') as old:
                    scans={int(t[0]):(t,b) for t,b in zip(old['stamps'],old['depth'],strict=True)}
                with np.load(original) as real:
                    body=real['plant'];cmd=real['command'];mit=real['mit']
                with np.load(archive) as z:
                    for case in ps.fork.CASES:
                        for arm in ps.fork.ARMS:
                            p=z[arm+'_'+case+'_pose']
                            u=z[arm+'_'+case+'_mit']
                            mon=watch.Watch();gate=watch.GeometryGate(scene)
                            match=0;all_same=True
                            for a in range(1,len(p)):
                                k=idx+a-1;t=(k+1)*20;pair=None
                                all_same=all_same and k<len(body) and not cmd[k].any() and np.array_equal(p[a],body[k,:13]) and np.array_equal(u[a],mit[k])
                                if a>1 and (a-1)%5==0:
                                    pose=p[a-5]
                                    odom=[round(float(pose[0]),6),round(float(pose[1]),6),round(sim.gc.heading(pose),5)]
                                    depth=watch.render(scene,t-100,pose[:7],seed=871)
                                    if all_same:
                                        old_t,im=scans[t]
                                        require(np.array_equal(im,depth['depth_mm']) and np.array_equal(odom,old_t[2:]) and old_t[1]==t-100,'depth mismatch')
                                        match+=1
                                    pair=watch.observe(t,gate,depth,odom)
                                flag=mon.update(t,True,pair)
                                if pair is not None:
                                    logs.append(dict(site=site,trial=trial,case=case,arm=arm,at=t,stamp=t-100,
                                         displacement_upper_mm=mon.upper*1000,rotation_upper_deg=mon.yaw,fault=flag,baseline_matched=int(all_same)))
                                if flag:break
                            require(match>=6,'too few old frames')
                            events.append(dict(site=site,trial=trial,case=case,arm=arm,matched=match,
                                    fault=flag or 'none',fault_at=t if flag else None,after_trigger_ms=t-first*20 if flag else None,
                                    after_cut_ms=t-cut*20 if flag else None,observed_mm=mon.upper*1000,observed_deg=mon.yaw))
    require(len(events)==72,'trial count')
    dest.mkdir();csv_out(dest/'复核.csv',events);csv_out(dest/'虚拟深度.csv',logs)
    for r in events:
        if r['arm']=='active':print(r['site'],r['trial'],r['case'],r['fault'],r['after_trigger_ms'],r['observed_mm'],r['observed_deg'])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
