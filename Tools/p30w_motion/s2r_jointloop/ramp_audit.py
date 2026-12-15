"""Equal physical windows for both braking controllers. No late high-speed samples."""
from pathlib import Path
import sys
import numpy as np
from s2r_contact.catalog import read,load,csv_out,sha,require
from s2r_traction.hold_check import samples


def align(folder,i,end):
    with np.load(folder/'trace.npz') as z:
        q=np.vstack((z['warm'],z['plant'][:,:13]))
        d=q[159+i:,:2]
        v=samples(q)[0][159+i:]
        stop=np.flatnonzero(v)[0]
        effort=z['torques'][i:end]
        j=np.argmax(effort[:,0])
        log=load(folder/'review.json')
        r=log['restarts']
        return dict(peak=effort[j,0],over=int(effort[:,2].sum()),brake=effort[:,1].max(),
              stop_ms=20*stop,max_mm=np.max(np.linalg.norm(d[:stop+1]-d[0],axis=1))*1e3,
              resume_ms=r[0][1]-i*20 if r else None)


def run(root):
    target=root/'短窗制动'
    rows=[]
    for r in read(target/'对照.csv'):
        rel=Path(r['group'])/r['name']
        a=target/rel
        b=root/rel
        require(sha(a/'trace.npz')==r['trace_sha'] and sha(a/'review.json')==r['review_sha'],'sha')
        i=int(r['start_ms'])//20
        # The first 1.2s include the saturation spike and always precede a restart.
        start=i+60
        x,y=align(b,i,start),align(a,i,start)
        for k,p in [(x,'baseline_'),(y,'trial_')]:
            require(k['stop_ms']==int(r[p+'stop_ms']) and abs(k['max_mm']-float(r[p+'excursion_mm']))<1e-7,'window')
        rows.append(dict(name=r['name'],group=r['group'],mode=r['mode'],model=r['model'],
          **{'old_'+k:u for k,u in x.items()},**{'new_'+k:u for k,u in y.items()},
          **{'delta_'+k:y[k]-x[k] for k in x if y[k] is not None and x[k] is not None},
          **({} if y['resume_ms'] is not None else dict(delta_resume_ms=None))))
    csv_out(target/'同窗.csv',rows)
    for label,subset in [('all',rows),('saturated',[r for r in rows if r['old_over']])]:
        print(label,len(subset))
        for k in ['old_over','new_over','old_peak','new_peak','delta_peak','old_max_mm','new_max_mm',
              'delta_max_mm','delta_stop_ms','delta_resume_ms']:
            a=np.array([r[k] for r in subset if r[k] is not None])
            print(k,len(a),'increased',int(sum(a>0)),'min/median/p95/max',np.round(np.percentile(a,[0,50,95,100]),4))


if __name__=='__main__':run(Path(sys.argv[1]))
