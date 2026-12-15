"""Timing identifiability. Compare command index rather than looking only at rounded residuals."""
import sys,json
from pathlib import Path
import numpy as np
from verify import ms,sha

path,folder=map(Path,sys.argv[1:])
raw=dict(np.load(path))
assert json.loads((folder/'audit.json').read_text())['sha256'][str(path)]==sha(path)
w,u,t=[raw[f'{k}_board_ns'] for k in ('state','target','imu')]
U=raw['target']
X=raw['state']
changed=np.any(U[1:,:,:2]!=U[:-1,:,:2],axis=(1,2))
rows=[]
for label,(a,b) in zip(('L1','R1','L2','R2'),raw['turn_command_board_ns']):
    k=np.flatnonzero((w>=a+1000*ms)&(w<b-1000*ms))
    i=np.searchsorted(u,w[k]+1)-1
    ix=np.searchsorted(u,w[k]-5*ms+1)-1
    assert np.array_equal(ix,i-3)
    age=(w[k]-u[ix])/ms
    next_age=(w[k]-u[ix+1])/ms
    target_tick=np.flatnonzero((u[1:]>=a+1000*ms)&(u[1:]<b-1000*ms)&changed)+1
    t1=u[target_tick]
    deltas={}
    for name,h,back in [('joint_prev',w,1),('imu_prev',t,1),('imu_prev2',t,2)]:
        deltas[name]=float(np.median((t1-h[h.searchsorted(t1)-back])/ms))
    scan=[]
    for lag in range(7):
        c=U[i-lag,3::4,:]
        v=X[k,3::4,1]
        pred=c[:,:,4]*(c[:,:,1]-v)
        err=X[k,3::4,2]-.5*pred
        scan.append(np.mean(err**2)**.5)
    rows.append(dict(segment=label,ticks=len(k),changes=len(target_tick),clock= deltas,
             median_target_age_ms=float(np.median(age)),
             identical_index_delay_ms_open_closed=[float(max(next_age)),float(min(age))],
             pooled_effort_rmse_0_to_6_frames=scan))
lo=max(r['identical_index_delay_ms_open_closed'][0] for r in rows)
hi=min(r['identical_index_delay_ms_open_closed'][1] for r in rows)
print(rows)
print('All four turn segments, equal target index on',lo,'< lag_ms <=',hi)
(folder/'timing.json').write_text(json.dumps(dict(interval_open_closed=[lo,hi],segments=rows),indent=2))
