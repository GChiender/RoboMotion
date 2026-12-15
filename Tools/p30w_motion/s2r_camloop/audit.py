"""Recompute delivered pairs, vote onset, pixels and control response from sealed logs."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from s2r_crossdepth import scene as prev, zone
from s2r_crossdepth.clockfit import interp
from s2r_crossdepth.score import csvrows
from s2r_jointpatrol.frame_audit import delivery
from s2r_scenecam.rating import foreground
from s2r_lighting.scene import Room
from s2r_blind import world as driver
from .timing import HERE,MS,PROFILES,timeline
from s2r_newaisle.closed_metrics import geometry

sha,load,require=prev.sha,prev.load,prev.require

def first(mask):
    a=np.flatnonzero(mask)
    return int(a[0])*20 if len(a) else None

def overruns(pairs,extra=None,phase=0):
    if not (pairs.ndim==2 and pairs.shape[1]==6 and len(pairs)>1 and np.all(np.diff(pairs[:,0])==1)
        and np.all(pairs[:,1]<pairs[:,2]) and np.all(pairs[:,2]<=pairs[:,3])
        and np.all(pairs[:,3]<=pairs[:,4]) and np.all(pairs[:,5]>=0)):raise ValueError('D sequence')
    ready=pairs[1:,4] if extra is None else pairs[1:,3]+extra
    tick=((ready+phase-1)//(20*MS)+1)*20*MS-phase
    return tick-pairs[:-1,1]+pairs[:-1,5]

@lru_cache(None)
def sequence(profile):
    return np.asarray(list(timeline(profile).values()),dtype='i8')

def sweep():
    pairs=sequence('native')
    rows=[]
    limit=250*MS
    # For each adjacent pair the last permissible tick, less dequeue time, is the exact slack.
    for phase in range(20):
        offset=phase*MS
        last=(pairs[:-1,1]-pairs[:-1,5]+limit+offset)//(20*MS)*(20*MS)-offset
        room=last-pairs[1:,3]
        for tag in (None,0,5,10,15,17,18,20,25,30):
            a=overruns(pairs,tag*MS if tag is not None else None,offset)
            bad=np.where(a>limit)[0]
            rows.append(dict(phase_ms=phase,profile='native' if tag is None else 'edge'+str(tag),
                transitions=len(a),expired=len(bad),min_budget_ms=room.min()/MS,
                critical_seq=int(pairs[1+np.argmin(room),0]),worst_ms=a.max()/MS,
                first_failure_seq=int(pairs[1+bad[0],0]) if len(bad) else None))
    return rows

def camera(base,p,profile,meta,d):
    s=meta['layout']
    b,_,k=d['jobs'][0][:3]
    c=d['cases'][b]['cfg']['conditions'][k][s]
    room=Room(d['cases'][b]['cfg']['maps'][s])
    raw=base/'单穿/camera.npz'
    rgb,=base.rglob(s+'-rgb.npz')
    bus=p.parent.parent/'async.npz'
    with np.load(raw) as f, np.load(bus) as a, np.load(p) as z, np.load(rgb) as im:
        pairs=f['pairs'];ex=f['exposure'];cap=a['capture'];obs=a['updates'][30:]
        view=z['observations'];count=len(view);log=z['pairs']
        clock=im['clock'];px=im['rgb']
        state=np.vstack([z['warm'][-2:,:7],z['plant'][:,:7]])
    times=np.arange(count+1)*20
    table=sequence(profile)
    n=len(pairs)
    require(n==np.sum(table[:,2]<=times[-1]*MS) and np.array_equal(table[:n],pairs),'lost or changed frames')
    r=pairs[:,2];ticks=20*((r+20*MS-1)//(20*MS))
    require(cap.shape==(n+6,7) and np.array_equal(cap[6:,:4],np.c_[pairs[:,0]-1,ticks,pairs[:,1],pairs[:,4]])
        and np.all(cap[:,6]==1) and np.array_equal(cap[6:,4:6],clock[:,3].reshape(n,2)),'capture log')
    require(log.shape==(2*(n+6),6) and np.array_equal(log[12:,0],np.repeat(pairs[:,0]-1,2))
        and np.array_equal(log[12:,1],np.arange(2*n)%2) and np.all(log[12:,5]==1)
        and np.array_equal(log[12:,2],pairs[:,1:3].flatten()/MS)
        and np.array_equal(log[12:,3],np.repeat(pairs[:,4],2)/MS)
        and np.array_equal(log[12:,4],clock[:,3]),'trace log')
    require(np.array_equal(ex[:,0],np.repeat(pairs[:,0],2)) and np.array_equal(ex[:,[1,2,4,5]],clock)
        and np.array_equal(clock[:,:2],np.c_[np.repeat(ticks,2),np.arange(n*2)%2])
        and np.array_equal(ex[:,3],pairs[:,1:3].reshape(-1)) and len(px)==len(ex),'lens grid')
    arrived=delivery(pairs[:,4],times,obs[:,1]-6,times[-1])
    idx=obs[:,1].astype(int)
    stamps=np.r_[-104*MS-2188,pairs[:,1]-pairs[:,5]]
    require(np.array_equal(times,obs[:,0]) and np.array_equal(idx[:-1],view[:,15])
        and np.array_equal(obs[:-1,2],view[:,16]) and np.array_equal(view[:,13:15],cap[idx[:-1],4:6])
        and np.array_equal(obs[:,2],(times*MS-stamps[idx-5])/MS) and not view[:,12].any(),'delivered view')
    onset=first(obs[:,7])
    require(onset==first(obs[:,2]+20>250) and (onset is None)==(meta['fault']!='image_deadline'),'fault clock')
    for j,record in enumerate(ex):
        t=int(record[3]);cam=j%2
        q=interp(state,t+20*MS) if t<count*20*MS else state[-1]
        require(np.max(abs(q-record[6:]))<1e-10,'pose mismatch')
        target=foreground(c,None,t/MS,meta['start']) if meta['start'] is not None else None
        img=room.frame(q,cam,target)
        require(np.array_equal(img,px[j]),f'pixel {s} {t} {cam}')
        picture=Image.fromarray(img)
        vote=driver.sight.interpret(picture)
        require(vote==clock[j,2] and driver.classify(picture,vote)==clock[j,3],'recognition')
    return dict(pairs=n,delivered=arrived['arrived'],pending=arrived['pending'],pixels=len(px),
            max_age_ms=float(obs[:,2].max()),fault_ms=onset,first_alarm_ms=first(view[:,13]==1),
            first_unknown_ms=first(view[:,13]==2),clock_sha=sha(raw),bus_sha=sha(bus),rgb_sha=sha(rgb)),c

def trial(job):
    from s2r_newaisle.closure import pose,bound
    from s2r_waitstation.motion import inspect
    from .timing import BASE,HERE as REGISTER
    profile,s,old=job
    base=HERE/'试验'/profile/'4/ok'/s
    require((HERE/'日志'/(s+'_'+profile+'.log.rc')).read_text().strip()=='0','simulation process')
    p,=base.rglob('trace.npz')
    review=p.with_name('review.json')
    doc=load(review)
    case=load(p.parent.parent/'case.json')
    design=base/'单穿/设计.json'
    d=load(design)
    x=d['d_clock']
    require(x==dict(profile=profile,start_seq=7,parent=BASE,plan=sha(REGISTER/'plan.md'),
        run=sha(Path(__file__).with_name('run.py')),timing=sha(Path(__file__).with_name('timing.py'))),'changed run')
    b=d['jobs'][0][0]
    room=d['cases'][b]['cfg']['maps'][s]
    require(d['device'] is False and d['window']['device'] is False and s==doc['layout']==case['site']
        and d['station']['mode']==case['mode']==old['mode'] and case['route_sha']==old['route_sha']
        and case['npz']==sha(p) and case['decision']==sha(review)
        and doc['issue'] is None and doc['hit'] is None and doc['reason']==case['end'],'mission chain')
    oldp=prev.HERE/'试验/4/ok'/s/old['source']
    olddoc=load(oldp.with_name('review.json'))
    require(sha(oldp)==old['trace'] and doc['tasks']==olddoc['tasks']
        and room==load(prev.HERE/'试验/4/ok'/s/'单穿/设计.json')['cases'][b]['cfg']['maps'][s],'changed layout')
    cam,c=camera(base,p,profile,doc,d)
    z={};oldz={}
    for file,dst in [(p,z),(oldp,oldz)]:
        with np.load(file) as f:
            for key in ['plant','command','requested','mit','warm','observations']:dst[key]=f[key]
    n=len(z['command']);state=z['plant'];v=z['observations']
    require(n*20==case['ms'] and z['mit'].shape==(n,16,6) and state.shape==(n,45)
        and all(np.isfinite(q).all() for q in z.values()) and np.array_equal(z['warm'],oldz['warm']),'plant')
    shaft,=base.rglob(s+'-shaft.json');contacts,=base.rglob(s+'-contact.json')
    switches=load(contacts)
    require(switches['device'] is False and switches['mode']==case['mode'],'receipt model')
    stops=[]
    decisions=switches['decisions']
    for item,witness,photo,wait in zip(decisions,load(shaft),doc['checks'],inspect(z,doc,decisions),strict=True):
        i=item['slot'];act=item['action'];task=doc['tasks'][item['step']]
        f=p.with_name(f'station{i}.png')
        require(bound(task,i,room['points'][i-1]) and i==witness['station']==photo['station']
            and act==witness['action']==photo['action_id'] and item['captured']==witness['capture']==photo['ms']
            and item['decision']==witness['decision'] and item['allow'] and item['reason']==witness['reason']=='matched'
            and item['vote']==photo['predicted']==photo['expected']=='normal' and sha(f)==oldphoto(s,i),'station')
        mm,deg=pose(state[item['decision']//20-1],task[1],task[2])
        stops.append(dict(site=s,profile=profile,station=i,photo=sha(f),capture=item['captured'],decision=item['decision'],
                mm=mm,deg=deg,within=int(mm<=80 and abs(deg)<=5),**wait))
    mm,deg=pose(state[-1],room['start'],0)
    done=case['outcome']=='COMPLETED'
    hold,=base.rglob('hold.npz')
    body,=base.rglob(s+'-body.npz')
    with np.load(hold) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    with np.load(body) as w:q=w['q']
    zoneinfo={}
    ramp=peak=motion=overlap=cmd_overlap=entered=None
    if done:
        require(case['end']=='complete' and case['n']==case['acks'] and [r['station'] for r in stops]==[1,2,3]
           and not doc['fault'] and doc['start']==c['at'] and q.shape==(40001,7)
           and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:1000,:7]])),'incomplete')
        zoneinfo=zone.evidence(*zone.series(q,c),active[:1000],z['command'][:1000].any(axis=1))
        zoneinfo['gap_mm']=geometry(q,c)[1]
    else:
        onset=cam['fault_ms']
        i=onset//20
        tail=z['command'][i:]
        require(onset is not None and case['outcome']=='REVIEW' and not stops and np.all(v[i:,18])
                and not z['requested'][i:].any() and not v[i:,17].any() and not active[-5:].any(),'review or motion')
        ramp,peak=brake(z['command'][i-1],tail)
        motion=int(20*(np.flatnonzero(active[i:])[-1]+1)) if active[i:].any() else 0
        if doc['start'] is not None:
            require(doc['start']==c['at'] and len(q)==n*40+1 and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:,:7]])),'short trace')
            # Score only observed substeps. No extrapolation beyond the last recorded state.
            inside=prefix_zone(q,c)[:-1].reshape(n,40)
            entered=float(inside.sum())*.5
            overlap=float(inside[active].sum())*.5
            cmd_overlap=float(inside[z['command'].any(axis=1)].sum())*.5
    oldv=oldz['observations']
    def difference(k):
        u,w=z[k],oldz[k];l=min(len(u),len(w))
        return first((u[:l]!=w[:l]).reshape(l,-1).any(axis=1))
    rec=doc['restarts'];prior=olddoc['restarts']
    require(len(rec)<=1 and len(prior)==1,'different event')
    row=dict(site=s,profile=profile,mode=case['mode'],shape_sha256=old['shape_sha256'],route_sha=case['route_sha'],
        source=p.relative_to(base).as_posix(),trace=sha(p),parent_trace=old['trace'],design=sha(design),pose=sha(body),
        peaks=sha(hold),end_ms=case['ms'],steps=case['n'],acks=case['acks'],complete=int(done),reason=case['end'],
        home_mm=mm if done else None,home_deg=deg if done else None,photos=len(stops),**cam,
        old_alarm_ms=first(oldv[:,13]==1),old_early_ms=first(oldv[:,12]),
        old_block_ms=prior[0][0],old_resume_ms=prior[0][1],block_ms=rec[0][0] if rec else None,
        resume_ms=rec[0][1] if rec else None,delta_end_ms=case['ms']-int(old['end_ms']) if done else None,
        first_cmd_change=difference('command'),first_mit_change=difference('mit'),first_state_change=difference('plant'),
        yaw_ramp_ms=ramp,peak_after_rad_s=peak,remaining_motion_ms=motion,observed_inside_ms=entered,
        observed_body_overlap_ms=overlap,observed_cmd_overlap_ms=cmd_overlap,
        last_motion_end_ms=int(20*(np.flatnonzero(active)[-1]+1)) if active.any() else 0,
        approved=int(done and mm<=80 and abs(deg)<=5 and all(q['within'] for q in stops)
            and zoneinfo['stop_ok'] and zoneinfo['exposure_ok'] and zoneinfo['gap_mm']>0))
    return row,stops,(dict(site=s,profile=profile,**zoneinfo) if done else None)

@lru_cache(None)
def oldphoto(site,i):
    a,=[a for a in csvrows(prev.HERE/'巡检/到站.csv') if a['site']==site and a['station']==str(i) and a['arm']=='4']
    return a['photo']

def brake(prev,tail):
    y=np.r_[prev[2],tail[:,2]]
    require(not tail[:,:2].any() and abs(y[-1])==0 and np.allclose(y[1:],np.sign(y[:-1])*np.maximum(0,abs(y[:-1])-.04),atol=1e-10,rtol=0),'unexpected brake')
    return int(20*np.count_nonzero(y[1:])),float(max(abs(y[1:])))

def prefix_zone(q,c):
    t=np.arange(len(q))*.5-c['reference']
    x,y,h=c['anchor']
    u=c['side']*np.interp(t,[-3648,-1648,0,1440],[-3.,-1.75,-.72,.72])
    w,a,b,z=q[:,3:].T
    heading=np.arctan2(2*(w*z+a*b),1-2*(b*b+z*z))
    xy=(x+1j*y+(c['distance']+1j*u)*np.exp(1j*h)-q[:,0]-1j*q[:,1])*np.exp(-1j*heading)
    return (t>=-3648)&(t<1440)&(xy.real>=-.40)&(xy.real<=1.90)&(abs(xy.imag)<=.84)
