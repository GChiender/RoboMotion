"""Rescore immutable simulated motion against the same delayed depth gate and drift monitor."""
from pathlib import Path
import numpy as np
from s2r_mission.branch import m,sim,require,read,csv_out
from s2r_drift import watch
from s2r_corridor.mount import mount
from s2r_precision.optics import camera

def evaluate(scene,p,idx,goal,heading):
    mon=watch.Watch()
    gate=watch.GeometryGate(scene)
    scans=[]
    for a in range(1,len(p)):
        t=(idx+a)*20
        pair=None
        if a>1 and (a-1)%5==0:
            pose=p[a-5]
            odom=[round(float(pose[0]),6),round(float(pose[1]),6),round(sim.gc.heading(pose),5)]
            depth=watch.render(scene,t-100,pose[:7],seed=871)
            pair=watch.observe(t,gate,depth,odom)
            goal_check=gate.check(t,sim.render(scene,t-100,pose[:7]),odom,[*goal,heading])
        flag=mon.update(t,True,pair)
        if pair is not None:
            scans.append(dict(depart_ms=t,stamp=t-100,drift_mm=mon.upper*1000,yaw_upper_deg=mon.yaw,
                   fault=flag or 'none',goal_mm=(None if goal_check['error_m'] is None else goal_check['error_m']*1000),goal_deg=goal_check['error_deg'],
                   target_allowed=int(goal_check['safe_to_continue'])))
        if flag:break
    return scans

if __name__=='__main__':
    import sys
    src,dest=map(Path,sys.argv[1:])
    maps=m.load(src/'drift/early/K32-0-sr9-T3.5/sync100/late/45/normal/normal/bounded/地图.json')
    with mount(45),camera():
        for r in m.load(dest/'index.json'):
            with np.load(dest/(r['site']+'.npz')) as z:
                for arm in m.load(dest/'plan.json')['arms']:
                    scans=evaluate(maps[r['site']],z[arm+'_dry_pose'],r['start'],r['goal'],r['heading'])
                    print(r['site'],arm,scans[-1],flush=True)
