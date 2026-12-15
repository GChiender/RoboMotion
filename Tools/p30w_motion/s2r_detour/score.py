"""Closed-loop patrol evidence. Scene truth enters only this post-run evaluation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from s2r_blind import audit
from s2r_watch import evaluate
from s2r_impact import spacing
from s2r_async.ground_score import yaw
from . import corrected, experiment as ex
from .experiment import HERE,OLD,phase,require,sha,run
from s2r_mission.branch import csv_out,read

load=evaluate.load
classic=spacing.world


def truth(c,age):
    """Reconstruct the common sweep independently, including 900 ms of approach."""
    u=np.asarray(age)-c['start']
    x,y,h=c['anchor']
    present=((u>=-900)&(u<1440))|((u>=1640)&(u<3980))
    lateral=np.where(u<1440,u-720,3260-u)*.001*c['side']
    return (x+c['distance']*np.cos(h)-lateral*np.sin(h),
            y+c['distance']*np.sin(h)+lateral*np.cos(h),present&c['target'])


def clearance(cells,q):
    result=np.full(len(q),np.inf)
    for a,b,c,d,_ in cells:
        dx=np.maximum(0.,np.maximum(a-q[:,0],q[:,0]-c))
        dy=np.maximum(0.,np.maximum(b-q[:,1],q[:,1]-d))
        np.minimum(result,np.hypot(dx,dy),out=result)
    return float(result.min())


def budget(zone,stop,missing,complete,corridor):
    return bool(complete and not missing and corridor and (not zone or stop))


def additional(path,poses,s,c,z,body,log,ob,h,scan,arm,cells):
    result,rows=evaluate.measure(path,poses,s,c,z,body,log,ob,h,scan)
    n=result['horizon_ms']//20
    t=np.arange(n)*20
    x,y,present=spacing.world(c,t-c['at'])
    # Use the poses actually rendered to the simulated range channel, before quantization.
    q=body[:n]
    dx=x-q[:,0];dy=y-q[:,1];angle=yaw(q)
    a=np.round(dx*np.cos(angle)+dy*np.sin(angle),2)
    b=np.abs(np.round(dy*np.cos(angle)-dx*np.sin(angle),2))
    intercept=present&(a>=-.4)&(a<=1.90)&(b<=1.65 if arm=='broad' else ((b<=.84)|((a>=.64)&(b<=1.10))))
    require(np.all(scan[:n,2][intercept]==0),'missed direct return')
    # The marked area is for planning only. Check every stored plant sample across the full route.
    min_dist=clearance(cells,body)
    stopped=bool(result['stopped']) if result['holds'] else True
    changed=[]
    for event in log['events']:
        if 'stale_credit' not in event:continue
        old,start=event['stale_credit']
        at=event['ms']
        require(old<start<=at and event['status']=='HOLD' and not event['permit'] and
            not event['current_clear'] and ob[at//20,8]==start,'mismatched reset')
        for onset,end,began in log['restarts']:
            if onset<=at<end:require(end-at>2000 and began>=start,'stale release')
        changed.append((at,old,start))
    starts=np.flatnonzero((scan[:n,2]==0)&present)
    came=np.flatnonzero(present)
    seq=np.flatnonzero(ob[:,17])
    onset=int(seq[0]*20) if seq.size else None
    require(onset==3000 and np.flatnonzero(z['requested'].any(axis=1))[0]*20==onset,'departure not aligned')
    route=sum(np.linalg.norm(np.diff(body[:,:2],axis=0),axis=1))
    target_at=c['at']+c['start']
    result.update(band_min_m=min_dist,met_band=int(min_dist>=.67),length_m=float(route),
                  expected_ms=target_at if c['target'] else None,reset_count=len(changed),
                  reset_at=changed[0][0] if changed else None,reset_old=changed[0][1] if changed else None,
                  reset_new=changed[0][2] if changed else None,stop_valid=int(stopped),
                  scene_at_ms=target_at-(900 if arm in ex.EARLY else 0) if c['target'] else None,
                  raw_seen_ms=int(t[starts[0]]) if len(starts) else None,active_samples=len(came),
                  observed_count=int(intercept.sum()),intersect=int(result['gap_mm'] is not None and result['gap_mm']<=0))
    for i,row in enumerate(rows):
        row.update(x=float(q[i,0]),y=float(q[i,1]),heading=float(angle[i]),
            person_x=float(x[i]) if present[i] else None,person_y=float(y[i]) if present[i] else None,
            range_expected=int(intercept[i]),range_raw=int(not scan[i,2]),range_received=int(not ob[i,10]),
            early_alarm=int(ob[i,12]),rgb=int(ob[i,11]))
    return result,rows


def one(args):
    root,cfg,model,key,rec=args
    s,name,a=key
    arm,k=name.split('_')
    require(key in cfg['jobs'],'job')
    gate=root/name/a/(s+'-gate.json')
    with ex.context(cfg,s,arm),patch.object(spacing,'world',truth if arm in ex.EARLY else classic),patch.object(
           audit,'metrics',lambda q,spec,*v:additional(gate,q,spec,*v,arm,cfg['closures'][s]['cells'])):
        groups=audit.one(args)
    r,=groups[0]
    r['source']='复验/'+r['source'].split('/',1)[1]
    require(sha(root/r['source'].split('/',1)[1])==r['trace'],'trace')
    controls=(not r['high_ms'] and not r['overlap_ms'] and not r['intersect'] and not r['missed']
              and r['holds']==r['restarts'] and r['stop_valid'] and not r['masked_permit_after260_ms'])
    no_entry=bool(r['target'] and not r['episodes'] and not r['truncated'])
    ok=budget(r['episodes'],r['still500'],r['truncated'],r['strict'],
              bool(controls and (arm not in ex.BYPASS or r['met_band'])))
    r.update(bypassed=int(no_entry and arm in ex.BYPASS and ok),outside=int(no_entry),joint=int(ok),
             label='avoid' if ok and no_entry else 'cross' if ok and r['target'] else 'empty' if ok else 'review')
    for group in groups:
        for row in group:row.update(branch=arm,condition=k)
    return groups


def matrix(root,out,n):
    cfg,model=corrected.design()
    require(cfg==load(root/'设计.json'),'matrix')
    jobs=[(root,cfg,model,key,rec) for key,rec in zip(cfg['jobs'],load(root/'回执.json'),strict=True)]
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,jobs))
    out.mkdir()
    groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
    require(len(groups[0])==97 and len(groups[2])==sum(r['signed'] for r in groups[0]),'counts')
    for name,rows in zip(('任务','签收','点检','时序'),groups,strict=True):
        columns=dict.fromkeys(dict.fromkeys(key for row in rows for key in row))
        csv_out(out/(name+'.csv'),[columns|r for r in rows])
        print(name,len(rows),flush=True)


if __name__=='__main__':matrix(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
