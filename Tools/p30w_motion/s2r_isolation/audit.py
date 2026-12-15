"""Score stops, 16-axis requests, station receipts and unmodified prior gates."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys
from s2r_frameguard.audit import (old,require,csvrows,load,sha,zone,geometry,ramp,end,save,
    pose,bound,inspect,parents,SIX,PREV)
from s2r_rate.receipts import confirmed
from .clock import event_window
from s2r_unified.run import registration
from s2r_unified.check import verify_images,monitor

def trigger(deadline,alarm,timeout,fault):
    choices=[(t,name) for t,name in [(deadline,'image_deadline'),(alarm,'camera_stuck'),(timeout,'hold_timeout')] if t is not None]
    if not choices and fault is None:return None
    if not choices or min(choices)[0]!=fault:raise ValueError('unexplained clock')
    return min(choices)[1]

def score(base,s,tag,expected):
    orig=parents()[s]
    b=base/'试验'/tag/'4/ok'/s
    b0=PREV/'试验/rx20/4/ok'/s
    p=b0/orig['source']
    f,=b.rglob('trace.npz')
    d=load(b/'单穿/设计.json');d0=load(b0/'单穿/设计.json')
    require((base/'日志'/(s+'_'+tag+'.log.rc')).read_text().strip()=='0'
        and d.pop('unified')==dict(**registration(),treatment=tag)
        and d['d_clock']['profile']==tag and d['device'] is False,'registration')
    d['d_clock']['profile']='rx20';d0.pop('pairpath')
    require(d==d0 and sha(p)==orig['trace'],'unexpected intervention')
    doc=load(f.with_name('review.json'));case=load(f.parent.parent/'case.json')
    require(doc['issue'] is None and doc['hit'] is None and doc['model']=='sr9'
        and doc['layout']==case['site']==s and case['decision']==sha(f.with_name('review.json'))
        and case['npz']==sha(f) and case['route_sha']==orig['route_sha']
        and case['mode']==orig['mode'] and doc['tasks']==load(p.with_name('review.json'))['tasks'],'episode')
    cam,c=verify_images(b,tag,s,f,doc,d)
    clock_fault=cam.pop('fault_ms')
    z={}
    with np.load(f) as arr:
        for k in ('plant','command','requested','mit','warm','observations'):z[k]=arr[k]
    v=z['observations'];n=len(v);state=z['plant']
    require(20*n==case['ms'] and state.shape==(n,45) and z['mit'].shape==(n,16,6) and
        all(np.isfinite(x).all() for x in z.values()),'plant state')
    info=monitor(b,tag,s,f,doc,v)
    with np.load(p) as olddata:
        require(np.array_equal(olddata['warm'],z['warm']),'initial state')
        def diff(k):
            x,y=olddata[k],z[k]
            l=min(len(x),len(y))
            return old.first((x[:l]!=y[:l]).reshape(l,-1).any(axis=1))
        dc,dm,dp=map(diff,('command','mit','plant'))
        if tag in ('clean','clear') and doc['fault'] is None:
            require(n==len(olddata['plant']) and dc==dm==dp==None and (tag=='clear' or sha(f)==orig['trace']) and np.array_equal(z['requested'],olddata['requested']),'clean trajectory')
    with np.load(next(b.rglob('hold.npz'))) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    with np.load(next(b.rglob(s+'-body.npz'))) as h:q=h['q']
    m=min(n,1000)
    require(q.shape==(m*40+1,7) and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:m,:7]]))
        and c['at']==doc['start'],'motion clock')
    crossing=None
    if info['first_release'] is not None and event_window(c['reference'],m):
        crossing=zone.evidence(*zone.series(q,c),active[:m],z['command'][:m].any(axis=1))
        crossing.update(site=s,profile=tag,gap_mm=geometry(q,c)[1])
    fault=old.first(v[:,18]!=0);zero=quiet=travel=turn=mm=angle=None
    complete=case['outcome']=='COMPLETED'
    if crossing is None:require(not complete and doc['fault'] is not None,'missing crossing')
    at=fault//20 if fault else n
    entry=z['command'][at-1]
    revoked=not np.any(z['requested'][at:])
    require(clock_fault==(expected if expected is not None and expected<n*20 else None),'clock proof')
    reason=trigger(clock_fault,info['alert_ms'],info.get('timeout_ms'),fault)
    if info['first_release'] is None:
        require(not z['requested'].any() and not z['command'].any() and not v[:,17].any(),'unexpected departure')
    room=d['cases'][d['jobs'][0][0]]['cfg']['maps'][s]
    receipts=load(next(b.rglob(s+'-contact.json')))['decisions']
    shaft=load(next(b.rglob(s+'-shaft.json')))
    nvalid=confirmed(receipts,doc['checks'],shaft,doc['replies'],fault)
    pending=len(receipts)-nvalid
    if pending:
        j=nvalid+1
        require(not complete and sha(f.with_name(f'station{j}.png'))==old.oldphoto(s,j)
                and doc['checks'][-1]['predicted']==doc['checks'][-1]['expected']=='normal','pending photo')
    receipts=receipts[:nvalid]
    visits=[]
    for r,w,snap,h in zip(receipts,shaft,doc['checks'][:nvalid],inspect(z,doc,receipts),strict=True):
        k=r['slot'];goal=doc['tasks'][r['step']];picture=sha(f.with_name(f'station{k}.png'))
        require(k==w['station']==snap['station'] and picture==old.oldphoto(s,k) and bound(goal,k,room['points'][k-1])
            and r['action']==w['action']==snap['action_id'] and r['captured']==w['capture']==snap['ms']
            and r['decision']==w['decision'] and r['allow'] and r['reason']==w['reason']=='matched'
            and r['vote']==snap['expected']==snap['predicted']=='normal','receipt')
        err,deg=pose(state[r['decision']//20-1],goal[1],goal[2])
        visits.append(dict(site=s,profile=tag,station=k,photo=picture,at=r['captured'],ack=r['decision'],
            error_mm=err,error_deg=deg,within=int(err<=80 and abs(deg)<=5),**h))
    if complete:
        require(fault is None and not doc['fault'] and case['end']=='complete'
            and case['acks']==case['n'] and [r['station'] for r in visits]==[1,2,3],'completion')
        mm,angle=pose(state[-1],room['start'],0)
    else:
        if info['handoff_veto'] is not None:reason='bay_observation' if not info['first_release'] else 'camera_restart'
        require(case['outcome']=='REVIEW' and doc['fault']==case['end']==reason
            and fault is not None and all(r['ack']<fault for r in visits),'unexplained review')
        i=fault//20
        require(not v[i:,17].any() and v[i:,18].all() and not z['requested'][i:].any()
            and not active[-5:].any() and n*20-fault>=7600,'unsafe or incomplete response')
        zero=ramp(z['command'],i);quiet=end(active[i:])
        travel=float(1000*np.max(np.linalg.norm(state[i:,:2]-state[i-1,:2],axis=1)))
        w,x,y,r=state[i-1:,3:7].T
        yaw=np.unwrap(np.arctan2(2*(w*r+x*y),1-2*(r*r+y*y)))
        turn=float(np.rad2deg(np.max(abs(yaw-yaw[0]))))
    permitted=int(complete and mm<=80 and abs(angle)<=5 and all(k['within'] for k in visits)
        and crossing['stop_ok'] and crossing['exposure_ok'] and crossing['gap_mm']>0 and not (v[:,13:15]==2).any())
    require(len(doc['restarts'])<=1,'recovery')
    restart=doc['restarts'][0][1] if doc['restarts'] else None
    permit=old.first(v[:,17])
    if tag=='releaseR' and info['handoff_veto'] is not None:
        require(not restart and fault<=info['prior_resume_ms'] and not z['command'][fault//20:].any(),'rearm')
    row=dict(site=s,first_permit=permit,resume_ms=restart,requests=int(z['requested'].any(axis=1).sum()),profile=tag,mode=orig['mode'],shape_sha256=orig['shape_sha256'],route_sha=orig['route_sha'],
        source=f.relative_to(b).as_posix(),trace=sha(f),parent_trace=orig['trace'],complete=int(complete),
        qualified=permitted,reason=case['end'],end_ms=case['ms'],visits=len(visits),pending_capture=pending,old_six=int(s in SIX),
        fault_ms=fault,zero_ms=zero,quiet_ms=quiet,travel_mm=travel,yaw_deg=turn,home_mm=mm,home_deg=angle,
        first_cmd=dc,first_mit=dm,first_plant=dp,stop_ms=old.first(v[:,7]>0),
        restarts=len(doc['restarts']),**info,**cam)
    row.update(cross_covered=int(crossing is not None),pre_vx=float(entry[0]),pre_vy=float(entry[1]),
              pre_wz=float(entry[2]),revoked=int(revoked and fault is not None),axes=int(z['mit'].shape[1]))
    return row,crossing,visits

