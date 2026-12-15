"""Re-run each original simulated dispatch prefix, using the pre-existing Ramp candidate."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from unittest.mock import patch
from s2r_jointloop import ramp as r
from s2r_initial.guard_score import prefix,still
from s2r_initial.sites_run import offline
from s2r_contact.catalog import load,read,require,sha,csv_out,write

def judge(z,meta,start,cap):
    i=start//20
    q=np.vstack([z['warm'][-1],z['plant'][:cap,:13]])
    ob=z['observations'][:cap]
    stop=still(q)
    done=np.flatnonzero(stop[i:i+61])
    span=slice(i,i+60)
    effort=z['torques'][span]
    rest=meta['restarts']
    clear=(ob[:,10]==1)&(ob[:,11]==0)
    ok=all(r.audit.confirm(stop,clear,t//20) and r.audit.confirm(ob[:,6]>0,clear,t//20) for _,t,_ in rest if t<cap*20)
    resume=[t-start for _,t,_ in rest if t<cap*20]
    shift=np.linalg.norm(q[i:i+61,:2]-q[i,:2],axis=1)
    return dict(peak=effort[:,0].max(),over=int(effort[:,2].sum()),shift=1000*shift.max(),
                speed=np.linalg.norm(q[i,7:9]),still=20*int(done[0]) if len(done) else -1,
                resume=resume[0] if resume else -1,attempts=len(resume),qualified=int(ok),
                contact=int(bool(meta['hit'])),fault=meta['fault'],issue=meta['issue'])

def one(job):
    out,orig,room,row=job
    old=orig/row['trace']
    review=old.with_name('review.json')
    require(sha(old)==row['trace_sha'] and sha(review)==row['review_sha'],'source')
    before=load(review)
    start=before['start']
    limit=start+6400
    with patch.object(r.hold_plant,'Hold',r.Ramp):
        meta=r.m.trial((out,room,'flat',row['model'],'clean',limit))
    f=out/meta['name']
    new=f/'trace.npz'
    after=load(f/'review.json')
    require(after['start']==start and before['tasks']==after['tasks'],'different case')
    with np.load(old) as a,np.load(new) as b:
        r.audit.verify(b)
        cap=limit//20
        i=prefix(a,b)
        info=dict(id=room['id'],label=room['label'],model=row['model'],start=start,changed=i*20 if i is not None else -1,
              ticks=len(b['plant']),reason=after['reason'],source=row['trace_sha'],file=meta['name'],sha=meta['npz'],review=meta['decision'])
        for key,z,log in [('old',a,before),('new',b,after)]:
            info.update({key+'_'+k:v for k,v in judge(z,log,start,cap).items()})
        return info

def run(src,orig,out,n):
    maps=load(src/'地图.json')
    rows=read(src/'逐圈.csv')
    require(len(maps)==60 and len({(z['model'],z['id']) for z in rows})==len(rows)==120,'matrix')
    out.mkdir()
    jobs=[(out,orig,dict(maps[z['id']],id=z['id'],name=maps[z['id']]['label']),z) for z in rows[:n]]
    write(out/'设计.json',dict(code=sha(Path(__file__)),treatment=sha(Path(r.__file__)),baseline=sha(src/'逐圈.csv'),
              plan=sha(Path(__file__).with_name('plan.md')),matrix=[(j[3]['id'],j[3]['model']) for j in jobs]))
    with ProcessPoolExecutor(max_workers=min(8,n)) as pool:data=list(pool.map(one,jobs))
    csv_out(out/'制动对照.csv',data)

if __name__=='__main__':
    offline()
    run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
