"""Additional challenge. Fresh local stop control versus stale absolute pose; archive never re-authorized."""
from pathlib import Path
import math,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .uncertainty import goal,inventory,archive,check,world,offset,write,judge,trailing
from .uncertainty_motion import conf

def authorization(stop_now,stop_last,position,heading,age):
    # Illustrative movement allowance under the speed limits. Body gyro z alone cannot bound true yaw rate.
    return stop_now&stop_last&(position+.01*age<=.08)&(heading+math.degrees(.05)*age<=5.)

def one(job):
    k,l,z=archive(job,('plant','warm','observations'))
    ob=z['observations'];q,v,g=world(z)
    obs_stop=np.r_[ob[:,6]>0,l['events'][-1]['stop']]
    n=len(q);grid=np.arange(n)
    goals=np.asarray(list(map(goal,l['tasks'])))
    starts=np.array([e['ms']//20 for e in l['events'] if e['status']=='ACCEPTED'])
    ends=np.array([e['ms']//20 for e in l['replies']])
    action=np.searchsorted(starts,grid,side='right').clip(1)-1
    active=(grid>=starts[action]+25)&(grid<=ends[action])
    pose=ob[:,2:5]
    d,a=offset(q,goals[action])
    v26=trailing(v);g26=trailing(g)
    ok=judge(trailing(d),trailing(a),v26,g26)
    strict=obs_stop&np.r_[False,obs_stop[:-1]]
    details=[]
    for i,j in enumerate(ends):
        if strict[j]:continue
        # At a receipt the active goal changes in the next archival tick. Keep the ORIGINAL goal for the probe.
        for plus in range(0,min(11,len(pose)-j)):
            t=j+plus
            x,y=offset(pose[t],goals[i])
            ex,ey=offset(q[t-25:t+1],goals[i])
            details.append(dict(**k,index=i,ms=t*20,after_ms=plus*20,original=int(plus==0),
              true_mm=max(ex)*1000,true_deg=max(ey),true_speed_mm_s=v26[t]*1000,true_spin=g26[t],
              true_ok=int(judge(max(ex),max(ey),v26[t],g26[t])),estimated_stop=int(obs_stop[t]),
              double_stop=int(strict[t]),double_accept=int(strict[t] and x<=.08 and y<=5)))
    totals=[]
    # All archived receipt timestamps have a pose at least 100 ms earlier.
    for age in (100,120,200):
        pos=pose[(grid-age//20).clip(0)]
        error,yaw=offset(pos,goals[action])
        for label,accept in [('stale_all',obs_stop[(grid-age//20).clip(0)]&(error<=.08)&(yaw<=5.)),
                   ('fresh_double',strict&(error<=.08)&(yaw<=5.)),
                   ('fresh_pad',authorization(obs_stop,np.r_[False,obs_stop[:-1]],error,yaw,age*.001))]:
            for level,mask in [('samples',active),('receipts',np.isin(grid,ends))]:
                totals.append(dict(**k,age=age,method=label,level=level,**conf(ok,accept,mask)))
    return details,totals

def run(dest):
    more=[];sums=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for a,b in pool.map(one,inventory(dest)):more.extend(a);sums.extend(b)
    write(dest/'续拍复核.csv',more)
    write(dest/'新旧时标.csv',sums)

if __name__=='__main__':run(Path(sys.argv[1]))
