"""Saved simulated horizontal depth strips. The alignment has no access to true robot pose."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import math,sys
import numpy as np
from s2r_jointloop.land import GeometryGate,CALIBRATION
from .uncertainty import inventory,archive,check,goal,load,world,offset,write,judge,angle

TYPES=('reference','minus20','plus20','scale101','front','late','prior50')
def challenge(depth,test):
    d=depth.astype(np.int32,copy=True)
    if test in ('minus20','plus20'):d[d>0]+=20 if test=='plus20' else -20
    if test=='scale101':d=np.rint(d*1.01).astype(np.int32)
    if test=='front':d[1]=0
    d[(d<200)|(d>8000)]=0
    return d

@lru_cache(1)
def maps(src):return load(src/'全图制动01/地图.json')

def one(job):
    key,l,z=archive(job,('warm','plant','observations','ranges'))
    p,v,w=world(z);gate=GeometryGate(maps(job[0])[key['site']])
    records=[]
    for i,(row,depth,r) in enumerate(zip(l['geometry'],z['ranges'],l['replies'],strict=True)):
        t=row['ms'];j=t//20
        target=goal(l['tasks'][i])
        a=np.array(row['prior'])
        check(i==r['index'] and r['accepted'] and t==r['ms'] and np.array_equal(row['goal'],target),'action')
        check(np.linalg.norm(a-z['observations'][j-5,2:5])<1e-10,'wrong local prior')
        dist,rot=offset(p[j-25:j+1],target)
        truth=bool(judge(dist.max(),rot.max(),max(v[j-25:j+1]),max(w[j-25:j+1])))
        for variant in TYPES:
            prior=a.copy()
            if variant=='prior50':prior+=np.array([.04,-.03,math.radians(2.)])
            frame=dict(depth_mm=challenge(depth,variant),stamp_ms=t-100,calibration=CALIBRATION)
            # Only advance the clock for the expired-data veto. Do not assess a fictitious pose at +60.
            out=gate.check(t+60*int(variant=='late'),frame,prior,target)
            if variant=='reference':check(out==row['result'],'different ICP')
            good=out['xy_m'] is not None
            if good:
                at=np.array([*out['xy_m'],out['yaw_rad']])
                current_mm,err=offset(at,p[j])
                old_mm,old_err=offset(at,p[j-5])
            records.append(dict(**key,index=i,ms=t,variant=variant,age_ms=out['age_ms'],truth=int(truth),
                accept=int(out['safe_to_continue']),allow=int(out['allow']),conflict=int(out['conflict']),
                reason=out['reason'],points=out['valid_points'],inliers=out['inliers'],
                location_mm=current_mm*1000 if good else None,heading_deg=err if good else None,
                capture_mm=old_mm*1000 if good else None,capture_deg=old_err if good else None,
                target_m=out['error_m'],target_deg=out['error_deg'],pad_m=out['position_pad_m'],pad_deg=out['yaw_pad_deg'],
                prior_m=out['prior_delta_m'],prior_deg=out['prior_delta_deg']))
    return records

def run(dest):
    tasks=inventory(dest)
    out=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,data in enumerate(pool.map(one,tasks)):
            out.extend(data)
            if i%20==19:print('ICP',i+1,len(out),flush=True)
    check(len(out)==len(TYPES)*2696,'count')
    write(dest/'测距逐项.csv',out)
if __name__=='__main__':run(Path(sys.argv[1]))
