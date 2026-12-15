"""Read the first archived scan. Rotate only the virtual camera extrinsic in a static comparison."""
import math, sys
from collections import Counter
from pathlib import Path
from hashlib import sha256
import numpy as np
from s2r_dispatch.collate import read,load,csv_out
from s2r_drift.run import require,watch,g
from s2r_jointloop.land import CALIBRATION

def run(root,source,out):
    rows=read(root/'check.csv')
    sites=load(source/'全部地图.json')
    active=[x for x in rows if x['onset']]
    stopped=[x for x in rows if not x['onset']]
    require(len(active)==224 and len(stopped)==16 and all(not x['restart'] for x in rows),'counts')
    phys=set()
    results=[]
    for x in rows:
        folder=root/x['scenario']/x['source']
        target=folder/load(folder/'result.json')['name']
        scene=sites[x['site']]
        gate=watch.GeometryGate(scene)
        with np.load(target/'trace.npz') as z:
            pose=z['warm'][0,:7]
            if x in stopped:
                require(not np.any(z['command']) and not np.any(z['requested']),'startup')
            else:
                j=int(x['imu_alarm'])//20
                require(not np.any(z['command'][j:]) and not np.any(z['requested'][j:]),'post alarm')
                phys.add(sha256(z['plant'].tobytes()).hexdigest())
        with np.load(folder/'monitor.npz') as z:
            t,stamp,*prior=z['stamps'][0]
            original=z['depth'][0]
        require(stamp==-3180 and t==-3080,'warmup')
        for deg in (0,45,90):
            if deg and x['scenario']!='common':continue
            angle=math.radians(deg)
            rot=np.array([math.cos(angle/2),0.,0.,math.sin(angle/2)])
            p=pose.copy()
            g.mj.mju_mulQuat(p[3:],pose[3:],rot)
            frame=watch.render(scene,int(stamp),p,seed=871)
            if deg==0:require(np.array_equal(frame['depth_mm'],original),'first frame')
            hypothesis=[*prior[:2],prior[2]+angle]
            r=gate.check(int(t),frame,hypothesis,hypothesis)
            if deg==0 and x in stopped:require(not r['safe_to_continue'],'unexplained refusal')
            results.append(dict(site=x['site'],name=scene['label'],model=x['model'],scenario=x['scenario'],
                angle_deg=deg,reason=r['reason'],valid=r['valid_points'],nx=r['x_support'],ny=r['y_support'],
                aligned=int(r['safe_to_continue']),preflight_refused=int(x in stopped)))
    print('Physical sequences after injection (includes warm approach)',len(phys))
    for d in (0,45,90):
        group=[v for v in results if v['angle_deg']==d and v['scenario']=='common']
        print(d,len(group),Counter((v['preflight_refused'],v['reason'])for v in group))
        print('rejected',[(v['site'],v['nx'],v['ny'])for v in group if not v['aligned'] and v['model']=='sr9'])
    csv_out(out,results)
    for k in ('common','common_slow'):
        a=[x for x in active if x['scenario']==k]
        print(k,len(a),len(set(v['site'] for v in a)),sum(bool(x['first80_ms']) for x in a))
        for field in ('lag_ms','alarm_mm','peak_mm'):
            values=[float(r[field])for r in a]
            print(field,min(values),max(values),a[values.index(max(values))]['site'])
        require(all((not x['first80_ms'] or 0<=int(x['lag_ms'])<int(x['first80_ms'])) and
                x['reason']=='inertial_motion' and x['imu_alarm']==x['review_ms'] for x in a),'late')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
