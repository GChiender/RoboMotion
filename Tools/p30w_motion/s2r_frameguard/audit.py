"""Independent reconstruction of delivery-time decisions, images, stops and task receipts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from functools import lru_cache
import numpy as np
import sys
from s2r_pairpath.response import old,require,csvrows,load,sha,zone,geometry,ramp,end,save,pose,bound,inspect
from s2r_pairpath.window import profile
from .run import PREV,HERE,PIN,pins,SIX,JOBS

def recompute(images,t,delivery,pos,seq,ready):
    if (not all(len(x)==len(t) for x in [images,delivery,pos,seq,ready])
        or not all(np.all(np.diff(x)>0) for x in [t,delivery,seq])
        or not np.isfinite(pos).all() or np.any(delivery<ready) or np.any(ready<t)):
        raise ValueError('observations')
    n=len(t)
    res=np.zeros((n,4),int)
    delta=pos[2:]-pos[:-2]
    periods=(t[2:]-t[:-2])/1000
    valid=(seq[2:]==seq[:-2]+2)
    res[2:,1]=valid & ((np.hypot(*delta[:,:2].T)>.01*periods)|(abs(delta[:,2])>.05*periods))
    for i in range(2,n):
        if valid[i-2]:
            res[i,0]=sum((1<<j) for j in (0,1) if
                np.array_equal(images[i-2,j],images[i-1,j]) and np.array_equal(images[i-1,j],images[i,j]))
    res[:,2]=res[:,0]*res[:,1]
    res[:,3]=np.maximum.accumulate(res[:,2]>0)
    return res

def mask(tag,j):
    return tag in ('both','shadow','still') or (tag=='front' and j==0) or (tag=='rear' and j==1)

def window(tag):
    return (500,2500) if tag=='still' else (7900,9900)

def rerender(root,tag,s,f,doc,d):
    a,b=window(tag)
    raw=profile('rx20')
    callbacks=(raw[:,2]+19999999)//20000000*20
    class Compare(old.Room):
        def __init__(self,*args):
            super().__init__(*args)
            self.last={};self.count=[0,0]
        def frame(self,q,j,point=None):
            im=super().frame(q,j,point)
            k=self.count[j];self.count[j]+=1
            if a<=callbacks[k]<b and mask(tag,j):return self.last[j]
            self.last[j]=im
            return im
    with patch.object(old,'sequence',lambda _:raw),patch.object(old,'Room',Compare):
        return old.camera(root,f,tag,doc,d)

def verify_stream(root,tag,s,f,v):
    raw=root/'单穿/guard.npz'
    with np.load(raw) as z:g=z['monitor']
    with np.load(next(root.rglob(s+'-rgb.npz'))) as z:im=z['rgb'];clock=z['clock']
    with np.load(f.parent.parent/'async.npz') as z:u=z['updates'][30:]
    with np.load(root/'单穿/camera.npz') as z:q=z['pairs']
    received=u[(u[:,4]==1)&(u[:,1]>=6)]
    n=len(received)
    pairs=im.reshape(len(im)//2,2,-1)
    ticks=clock[::2,0].astype(int)[:n]
    i=ticks//20
    require(len(g)==n and n>0 and (i<len(v)).all() and
        np.array_equal(g[:,:2],received[:,:2]) and np.array_equal(g[:,1],q[:n,0]-1)
        and np.array_equal(g[:,2],ticks) and np.array_equal(v[i,0],ticks),'camera binding')
    obs=np.c_[v[i,2:4],np.cumsum(v[:,5]*.02)[i]]
    require(np.array_equal(g[:,3:6],obs),'odometry or gyro')
    scores=recompute(pairs[:n],ticks,g[:,0],obs,g[:,1],q[:n,4]/1e6)
    require(np.array_equal(scores,g[:,6:]),'candidate mismatch')
    a,b=window(tag)
    injected=(ticks>=a)&(ticks<b)&(tag!='clean')
    def event(selection):
        k=np.flatnonzero(selection)
        return int(g[k[0],0]) if len(k) else None
    repeats=scores[:,0];hit=scores[:,2]
    # Count onsets per side, not repeated ticks from an already active episode.
    def edges(x):return x&~np.r_[False,x[:-1]]
    raw_onset=edges(repeats!=0)
    arm_onset=edges(hit!=0)
    active=np.flatnonzero(injected)
    matched=sum((1<<j) for j in (0,1) if mask(tag,j))
    detect=event(injected & edges((hit&matched)==matched)) if matched else None
    first_front=event(injected & edges((hit&1)!=0))
    first_rear=event(injected & edges((hit&2)!=0))
    delay_front=delay_rear=None
    if matched:
        if matched&1 and first_front is not None:delay_front=float(first_front-q[active[0],1]/1e6)
        if matched&2 and first_rear is not None:delay_rear=float(first_rear-q[active[0],2]/1e6)
    first=event(injected)
    alarm=event(arm_onset)
    recover=event((ticks>=b)&(repeats==0)) if first is not None else None
    require((len(active)==(b-a)//100 if matched else len(active)==0),'truncated injection')
    return dict(monitor=sha(raw),checked=n,first_rx=first,matched_ms=detect,first_flag=alarm,first_front=first_front,first_rear=first_rear,
        from_front_ms=delay_front,from_rear_ms=delay_rear,
        raw_alerts=int(raw_onset.sum()),raw_front=int(edges((repeats&1)!=0).sum()),
        raw_rear=int(edges((repeats&2)!=0).sum()),stationary_ticks=int(((repeats!=0)&(hit==0)).sum()),
        outside=int((arm_onset & ~injected).sum()),clear_ms=recover,
        latency_ms=detect-first if detect is not None else None,
        flag_side=int(hit[np.flatnonzero(hit)[0]]) if alarm is not None else 0)

@lru_cache(None)
def parents():
    require(sha(PREV.parent/'SHA256SUMS')==PIN,'parent')
    return {r['site']:r for r in csvrows(PREV/'巡检/执行.csv') if r['profile']=='rx20'}

def score(base,s,tag):
    orig=parents()[s]
    b=base/'试验'/tag/'4/ok'/s
    b0=PREV/'试验/rx20/4/ok'/s
    p=b0/orig['source']
    f,=b.rglob('trace.npz')
    d=load(b/'单穿/设计.json');d0=load(b0/'单穿/设计.json')
    require((base/'日志'/(s+'_'+tag+'.log.rc')).read_text().strip()=='0'
        and d.pop('frameguard')==dict(**pins(),treatment=tag)
        and d['d_clock']['profile']==tag and d['device'] is False,'registration')
    d['d_clock']['profile']='rx20';d0.pop('pairpath')
    require(d==d0 and sha(p)==orig['trace'],'unexpected intervention')
    doc=load(f.with_name('review.json'));case=load(f.parent.parent/'case.json')
    require(doc['issue'] is None and doc['hit'] is None and doc['model']=='sr9'
        and doc['layout']==case['site']==s and case['decision']==sha(f.with_name('review.json'))
        and case['npz']==sha(f) and case['route_sha']==orig['route_sha']
        and case['mode']==orig['mode'] and doc['tasks']==load(p.with_name('review.json'))['tasks'],'episode')
    cam,c=rerender(b,tag,s,f,doc,d)
    require(cam.pop('fault_ms') is None,'unexpected clock fault')
    z={}
    with np.load(f) as arr:
        for k in ('plant','command','requested','mit','warm','observations'):z[k]=arr[k]
    v=z['observations'];n=len(v);state=z['plant']
    require(20*n==case['ms'] and state.shape==(n,45) and z['mit'].shape==(n,16,6) and
        all(np.isfinite(x).all() for x in z.values()),'plant state')
    monitor=verify_stream(b,tag,s,f,v)
    with np.load(p) as olddata:
        require(np.array_equal(olddata['warm'],z['warm']),'initial state')
        def diff(k):
            x,y=olddata[k],z[k]
            l=min(len(x),len(y))
            return old.first((x[:l]!=y[:l]).reshape(l,-1).any(axis=1))
        dc,dm,dp=map(diff,('command','mit','plant'))
        if tag=='clean' and doc['fault'] is None:
            require(n==len(olddata['plant']) and dc==dm==dp==None and sha(f)==orig['trace'],'clean trajectory')
    with np.load(next(b.rglob('hold.npz'))) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    with np.load(next(b.rglob(s+'-body.npz'))) as h:q=h['q']
    m=min(n,1000)
    require(q.shape==(m*40+1,7) and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:m,:7]]))
        and c['at']==doc['start'],'motion clock')
    crossing=zone.evidence(*zone.series(q,c),active[:m],z['command'][:m].any(axis=1))
    crossing.update(site=s,profile=tag,gap_mm=geometry(q,c)[1])
    fault=old.first(v[:,18]!=0);zero=quiet=travel=turn=mm=angle=None
    complete=case['outcome']=='COMPLETED'
    require(fault==(None if tag=='shadow' else monitor['first_flag']),'inconsistent trip')
    room=d['cases'][d['jobs'][0][0]]['cfg']['maps'][s]
    receipts=load(next(b.rglob(s+'-contact.json')))['decisions']
    shaft=load(next(b.rglob(s+'-shaft.json')))
    visits=[]
    for r,w,snap,h in zip(receipts,shaft,doc['checks'],inspect(z,doc,receipts),strict=True):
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
        require(case['outcome']=='REVIEW' and doc['fault']==case['end']=='camera_stuck'
            and fault is not None and not visits,'unexplained review')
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
    row=dict(site=s,profile=tag,mode=orig['mode'],shape_sha256=orig['shape_sha256'],route_sha=orig['route_sha'],
        source=f.relative_to(b).as_posix(),trace=sha(f),parent_trace=orig['trace'],complete=int(complete),
        qualified=permitted,reason=case['end'],end_ms=case['ms'],visits=len(visits),old_six=int(s in SIX),
        fault_ms=fault,zero_ms=zero,quiet_ms=quiet,travel_mm=travel,yaw_deg=turn,home_mm=mm,home_deg=angle,
        first_cmd=dc,first_mit=dm,first_plant=dp,stop_ms=old.first(v[:,7]>0),
        restarts=len(doc['restarts']),**monitor,**cam)
    return row,crossing,visits

def compute(item):
    try:return score(*item)
    except Exception as exc:raise ValueError(item[1:]) from exc
def gather(dest,src=HERE):
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(compute,[(src,*job) for job in JOBS]))
    dest.mkdir()
    for name,rows in [('执行',[r for r,c,v in data]),('横穿',[c for r,c,v in data]),('到站',[k for r,c,v in data for k in v])]:
        save(dest,name,rows)
        print(name,len(rows))
if __name__=='__main__':gather(*map(Path,sys.argv[1:]))
