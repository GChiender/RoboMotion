"""Offline isolated missing-camera and expired-heartbeat trials on all saved maps."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import sys
import numpy as np
from unittest.mock import patch
from s2r_jointloop import ramp as r
from s2r_initial.guard_score import prefix,still
from s2r_initial.sites_run import offline
from s2r_contact.catalog import load,read,require,sha,csv_out,write
from s2r_jointloop import sight
normal=sight.packet

def clean_packet(origin,start,t,pose,old,c,seed):
    return normal(None,None,t,pose,old,c,seed)

def judge(z,log):
    ob=r.audit.verify(z)
    up=log['start']
    q=np.vstack([z['warm'][-1],z['plant'][:,:13]])
    t=ob[:,0].astype(int)
    fault=np.flatnonzero(ob[:,18])
    require(len(fault)>0,'not observed')
    j=int(fault[0])
    first=up+320
    require(t[j]==first+(220 if log['mode']=='gpt' else 80),'trip time')
    require(not np.any(ob[:j,7]) and np.all(ob[:j,10]) and not np.any(ob[:j,11]),'other veto')
    k=first//20
    if log['mode']=='pair_loss':
        p=z['pairs']
        dropped=p[p[:,5]==0]
        require(len(dropped)==1 and dropped[0,1]==1 and dropped[0,2]==first-4,'missing pair')
    fallback=[a for a in log['events'] if a['ms']>=t[j]]
    require(len(fallback)>0 and not any(a['permit'] for a in fallback),'post-fault permit')
    bad=bool(np.any(ob[j:,17]) or np.any(z['requested'][j:]) or log['restarts'] or not np.all(ob[j:,18]))
    stop=still(q)
    def when(x):
        found=np.flatnonzero(x)
        return int(found[0]*20) if len(found) else -1
    settled=when(stop[j:])
    zero=when((np.abs(z['command'][j:])<1.e-10).all(axis=1))
    speed=np.linalg.norm(q[j,7:9])
    osc=np.abs(q[j,12])
    def radius(a):return np.linalg.norm(q[a:,:2]-q[a,:2],axis=1).max()*1000
    return dict(trigger_ms=up,detected_ms=t[j],lag_ms=t[j]-first,reason=log['reason'],fault=log['fault'],
                withdrawn=int(not bad),settle_ms=settled,last_still=int(stop[-1]),zero_ms=zero,
                speed=speed,spin=osc,moving=int(speed>.01 or osc>.05),peak=z['torques'][j:,0].max(),
                over=int(z['torques'][j:,2].sum()),extent_mm=radius(j),from_reference_mm=radius(k),
                observed_ms=20*(len(t)-j),hit=int(bool(log['hit'])),issue=log['issue'])

def one(job):
    dest,room,model,mode=job
    with ExitStack() as stack:
        stack.enter_context(patch.object(sight,'marker',lambda *args:None))
        stack.enter_context(patch.object(sight,'packet',clean_packet))
        rows=[];traces=[]
        for kind in ('fixed','ramp'):
            if kind=='ramp':stack.enter_context(patch.object(r.hold_plant,'Hold',r.Ramp))
            result=r.m.trial((dest/kind,room,'flat',model,mode,13200))
            path=dest/kind/result['name']
            log=load(path/'review.json')
            z=stack.enter_context(np.load(path/'trace.npz'))
            traces.append(z)
            rows.append(dict(id=room['id'],label=room['label'],model=model,mode=mode,brake=kind,
                   file=result['name'],sha=result['npz'],review=result['decision'],**judge(z,log)))
        i=prefix(*traces)
        for row in rows:row['first_change_ms']=i*20 if i is not None else -1
        return rows

def run(src,out,n):
    maps=load(src/'地图.json')
    require(len(maps)==60,'sites')
    out.mkdir()
    for k in ('fixed','ramp'):(out/k).mkdir()
    jobs=[(out,dict(maps[g],id=g,name=maps[g]['label']),model,mode) for g in sorted(maps)[:n]
          for model in ('sr9','fit1') for mode in ('pair_loss','gpt')]
    write(out/'设计.json',dict(code=sha(Path(__file__)),plan=sha(Path(__file__).with_suffix('.md')),
          matrix=[(k['id'],m,f) for _,k,m,f in jobs],cases=2*len(jobs)))
    with ProcessPoolExecutor(max_workers=min(8,len(jobs))) as pool:
        result=[v for rows in pool.map(one,jobs) for v in rows]
    csv_out(out/'故障.csv',result)

if __name__=='__main__':
    offline()
    run(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
