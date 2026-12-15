from pathlib import Path
import numpy as np,json
rows=np.array(list(map(json.loads,open('通信/clock.jsonl'))),dtype=np.int64)[1:]
a,b,c=rows.T
assert (c>a).all() and (np.diff(a)>0).all()
mid=a+(c-a)//2
idx=[g[np.argmin((c-a)[g])] for g in np.array_split(np.arange(len(a)),32)]
x=(mid[idx]-mid[0])/1e9
y=(mid-b)[idx]/1e6
slope, intercept=np.polyfit(x,y,1)
def qs(arr):return dict(zip(['min','p50','p95','p99','max'],np.percentile(arr,[0,50,95,99,100]).tolist()))
r=dict(probes=len(mid),interval_s=(mid[-1]-mid[0])/1e9,clock_drift_ms_per_second=slope,linux_minus_board_ms_at_start=intercept,anchor_roundtrip_ms=qs((c-a)[idx]/1e6),anchor_residual_ms=qs(y-(slope*x+intercept)),probe_start_ns=int(mid[0]),probe_stop_ns=int(mid[-1]))
files=sorted(Path('复采/telemetry').glob('*/state.npz'))
for name,pref in [('imu','raw_imu_'),('joint',''),('target','raw_target_')]:
    stamp,rx=[np.concatenate([np.load(f)[pref+k+'_ns'] for f in files]) for k in ['send','rx']]
    keep=(rx>=mid[0])&(rx<=mid[-1])
    t=(rx[keep]-mid[0])/1e9
    diff=(rx[keep]-stamp[keep])/1e6
    latency=diff-(slope*t+intercept)
    r[name]=dict(samples=len(t),raw_difference_ms=qs(diff),estimated_ms=qs(latency),negative=int((latency<0).sum()))
print(json.dumps(r,indent=2))
