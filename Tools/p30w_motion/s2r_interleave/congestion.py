"""Decompose the deadline budget; do not simulate removal of time or drop frames."""
from pathlib import Path
from collections import Counter
import numpy as np
from .clock import HERE,MS,read,sha,require
from .long_check import compute
from s2r_camloop.report import save

def breakdown(ticks):
    out=[]
    for r in ticks:
        finish=r['rx_ns']+r['service_ns']
        start_delay=r['submit_lag_ns']+r['wait_ns']
        if not (r['ready_ns']==finish+start_delay<=r['commit_ns'] and r['late']==int(r['commit_ns']>r['deadline_ns'])):
            raise ValueError('time not accounted for')
        deadline=r['deadline_ns']
        reason=('service' if finish>deadline else 'submission' if finish+r['submit_lag_ns']>deadline
                else 'backlog' if r['ready_ns']>deadline else 'release' if r['late'] else 'on_time')
        out.append(dict(seq=r['seq'],reason=reason,budget_ns=deadline-r['rx_ns'],start_delay_ns=start_delay,
                         release_ns=r['commit_ns']-r['ready_ns'],service_ns=r['service_ns']))
    return out

def summarize(ticks):
    out=[]
    for start in range(0,len(ticks),576):
        block=ticks[start:start+576]
        reasons=Counter(v['reason'] for v in breakdown(block))
        def p95(col):return round(float(np.percentile([r[col] for r in block],95))/MS,3)
        out.append(dict(begin=start+7,end=start+6+len(block),count=len(block),unique=len({r['measure_seq'] for r in block}),
            late=sum(r['late'] for r in block),**{k:reasons[k] for k in ('service','submission','backlog','release','on_time')},
            wait_p95_ms=p95('wait_ns'),service_p95_ms=p95('service_ns'),elapsed_p95_ms=p95('latency_ns'),
            crops_avg=round(sum(r['crops'] for r in block)/len(block),4)))
    return out

def alert(source,stats):
    out=[]
    for r in stats:
        if r['reason']!='camera_stuck':continue
        base=source/r['site']
        with np.load(base/'单穿/unified.npz') as d:a=d['received']
        with np.load(base/'单穿/camera.npz') as d:c=d['pairs']
        with np.load(next(base.rglob('*-rgb.npz'))) as d:rgb=d['rgb']
        i=int(np.flatnonzero(a[:,11])[0])
        require(i>=5 and a[i,0]==int(r['fault_ms']),'first camera event')
        for side in range(2):
            if int(a[i,11])&(1<<side):
                imgs=rgb[2*(i-5)+side:2*i+side+1:2]
                require(len(imgs)==6,'image history')
                out.append(dict(site=r['site'],camera='rear' if side else 'front',serial=int(a[i,1]),
                   stamp_ms=int(a[i,0]),exposure_ms=float(c[i,1+side]-c[i-5,1+side])/MS,
                   stationary=int(not a[i,7]),six_equal=int(np.all(imgs==imgs[0])),period=int(a[i,8+side])))
    return out
def run(dest):
    _,ticks,_=compute(HERE)
    save(dest,'分段',summarize(ticks))
    save(dest,'开销',breakdown(ticks))
    notes=alert(HERE/'实跑15/试验/pauseC/4/ok',read(HERE/'评估15/执行.csv'))
    save(dest,'停图',notes)
    print(notes,Counter(v['reason'] for v in breakdown(ticks)))
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
