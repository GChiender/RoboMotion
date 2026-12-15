"""Independent truth scorer for every physics step, controller tick, RGB frame and patrol receipt."""
from pathlib import Path
import math,sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_visibility import audit as prev,scoring
from s2r_impact import score,spacing
from s2r_async.ground_score import yaw
from s2r_mission.branch import csv_out
from .runs import design,sim,sha,require,e,world

def scores(im,lookout):
    require(im.ndim==4 and im.shape[1:]==(54,96,3) and im.dtype==np.uint8,'rgb')
    x=im.astype(np.int16)
    r,g,b=x.transpose(3,0,1,2)
    raw=np.where((r>=45).sum(axis=(1,2))<54*32,2,((r>165)&(g<94)&(b<94)).sum(axis=(1,2))>=9)
    dark=(x.max(axis=-1)<45).sum(axis=1)>=44
    deny=dark[:,:12].all(axis=1)|dark[:,-12:].all(axis=1)
    if lookout:
        flat=(np.abs(x[:,[6,14,22]]-x[:,[47,39,31]])<=18).all(axis=(1,3))
        deny|=(flat[:,:12].sum(axis=1)>=10)|(flat[:,-12:].sum(axis=1)>=10)
    return raw,np.where((raw==0)&deny,2,raw)

def pixels(path,frames,a,c):
    with np.load(path) as z:rgb=z['rgb'];t,j,raw,code=z['clock'].T
    require(np.array_equal(t,np.repeat(np.arange(0,min(world.MS,frames[-1,1])+1,100),2)) and
            np.array_equal(j,np.arange(len(j))%2),'missing pixels')
    i=(t+600)//100
    base,v=scores(rgb,a=='lookout')
    require(np.array_equal(base,raw) and np.array_equal(v,code) and np.array_equal(v,frames[i,4+j]),'classification')
    covered=(j==0)&(t>=c['shade'])&(t<c['lift'])&~((t>=800)&(t<900)&c['slit'])
    if covered.any():
        x0=0 if c['side']<0 else 96-c['width']
        cols=np.arange(x0,x0+c['width'])
        pattern=(c['tone']+4*(cols%4))[:,None]+[0,3,-4]
        require((rgb[covered,:,x0:x0+c['width']]==pattern).all(),'screen not in image')
    added=np.flatnonzero((code==2)&(raw==0))
    first=int(i[added[0]]) if len(added) else None
    return dict(edge_frames=len(added),first_unknown_ns=int(frames[first,3]) if first is not None else None,
          first_unknown_stamp_ms=int(frames[first,1]) if first is not None else None,
          views=len(v),screen_frames=int(covered.sum()),changed_on_screen=int(((v!=raw)&covered).sum()))

def geometry(c,q):
    t=np.arange(len(q))*.5
    x,y,present=spacing.world(c,t-c['at'])
    dx,dy=x-q[:,0],y-q[:,1]
    h=yaw(q)
    fw=dx*np.cos(h)+dy*np.sin(h)
    lat=dy*np.cos(h)-dx*np.sin(h)
    gap=np.where(present,spacing.gap(fw,lat)*1000,np.inf)
    # Include all geometrically present targets even while the simulated return is shadowed.
    ahead=present&(np.round(fw,2)>=-.40)&(np.round(fw,2)<=1.90)
    inside=ahead&(np.abs(np.round(lat,2))<=.84)
    extended=inside|(ahead&(np.round(fw,2)>=.64)&(np.abs(np.round(lat,2))<=1.10))
    shade=(t>=c['shade'])&(t<c['lift'])&~((t>=800)&(t<900)&c['slit'])
    hidden=shade&present&(fw>.30)&(-c['side']*lat*48/math.tan(math.radians(59))>=(48-c['width'])*(fw-.30))
    return present,inside,extended,shade,hidden,gap,fw,lat,x,y,h

def metrics(q,s,c,z,body,log,ob,h,scan):
    end=min(world.MS,len(ob)*20)
    require(end>=c['at']+c['start']+3980 and len(q)==2*end+1 and np.isfinite(q).all() and np.array_equal(q[::40],body[:len(q[::40]),:7])
        and log['start']==c['at'] and np.allclose(q[c['at']*2,:2],log['origin'][:2],rtol=0,atol=1e-10),'clock')
    p,inside,ext,shade,hidden,gap,fw,lat,x,y,head=geometry(c,q)
    n=end//20
    require((scan[:n,2][(ext&~hidden)[:-1:40]]==0).all(),'raw observation beyond mask')
    first=ob[:n]; enabled=first[:,17].astype(bool)
    blocked=ob[:,7].astype(bool)
    events=score.episodes(inside[:-1],enabled,blocked[:n])
    starts=np.flatnonzero(np.diff(np.r_[False,blocked].astype(int))==1)
    restarts=log['restarts']
    require(all(not ob[i//20:j//20,17].any() for i,j,_ in restarts),'permit before restart')
    cmd=z['command'];req=z['requested']
    stop=[]
    for i in starts:
        j=next((b//20 for a,b,_ in restarts if a==20*i),len(ob))
        v=scoring.stable_index(h['peak_xy'][160:],h['peak_spin'][160:],i,j)
        zeros=np.flatnonzero(~cmd[i:j].any(axis=1))
        require(not ob[i:j,17].any() and not req[i:j].any(),'release during stop')
        stop.append((20*int(i),20*int(i+zeros[0]) if len(zeros) else None,20*v if v is not None else None,20*j))
    entry=events[0]['start'] if events else None
    deny,zero,stable,resume=stop[0] if stop else [None]*4
    overlap=(inside[:-1].reshape(n,40).sum(axis=1)*.5)*enabled
    before=sum(v['overlap'] for v in events)
    require(before==overlap.sum(),'timing')
    # A stop on an obstructed entry has a cost, even if its absence would not produce a conflict.
    live=any(p)
    index=int(np.argmin(gap)) if live else None
    early=next((v for v in stop if entry is not None and v[0]<=entry<v[3]),None)
    speed=np.hypot(body[:n,7],body[:n,8])
    fixed=[]
    for i in (0,index):
        if i is None or not live:fixed.append(None);continue
        dx=x[p]-q[i,0];dy=y[p]-q[i,1]
        cs=math.cos(head[i]);sn=math.sin(head[i])
        fixed.append(1000*float(spacing.gap(dx*cs+dy*sn,dy*cs-dx*sn).min()))
    charged=0.
    if c['lift']>0 and c['condition']!='texture':
        # exclude the first image propagation time and the one-frame aperture.
        active=shade[:-1].copy()
        active[:max(0,2*(c['shade']+260))]=False
        charged=.5*int((active&np.repeat(enabled,40)).sum())
    data=dict(masked_permit_after260_ms=charged,horizon_ms=end,initial_static_mm=fixed[0],closest_static_mm=fixed[1],start_ms=c['at'],appearance_ms=c['at']+c['start'] if live else None,
        first_mask_ms=c['shade'] if c['lift']>=0 else None,open_ms=c['lift'] if c['lift']>=0 else None,
        entry_ms=entry,deny_ms=deny,zero_ms=zero,stable_ms=stable,resume_ms=resume if restarts else None,
        last_resume_ms=restarts[-1][1] if restarts else None,overlap_ms=before,
        occupied_ms=.5*int(inside[:-1].sum()),hidden_ms=.5*int((inside&hidden)[:-1].sum()),
        late_resume=sum(int(inside[t*2]) for _,t,_ in restarts if t<=end),
        deny_lead_ms=entry-early[0] if early else None,stopped_before=int(bool(early and early[2] and early[2]<=entry)),
        stable_margin_ms=entry-early[2] if early and early[2] else None,
        stopped=int(bool(stop) and all(v[2] is not None for v in stop)),holds=len(stop),restarts=len(restarts),
        hold_ms=sum(j-i for i,_,_,j in stop),episodes=len(events),missed=sum(v['missed'] for v in events),
        empty_stop=int(not events and bool(stop)),unneeded=int(not events and c['condition']!='wall' and bool(stop)),
        gap_mm=float(gap[index]) if live else None,closest_ms=index*.5 if live else None,
        intrusion_ms=.5*int((gap[:-1]<=0).sum()),motion_at_entry=float(speed[int(entry//20)]) if events else None,
        peak_tilt=float(np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1))).max()))
    rows=[dict(t=l*20,occupied=int(inside[r]),hidden=int(hidden[r]),masked=int(shade[r]),overlap_ms=overlap[l],
        gap_mm=float(gap[r]) if p[r] else None,wx=x[r] if p[r] else None,wy=y[r] if p[r] else None,
        bx=q[r,0],by=q[r,1],heading=head[r],permit=int(enabled[l]),hold=int(blocked[l]),
        raw=int(scan[l,2]),clear=int(first[l,10]),rgb=int(first[l,11]),serial=int(first[l,15]),stop=int(first[l,6]),
        request=math.hypot(*req[l,:2]),command=math.hypot(*cmd[l,:2]),speed=speed[l],omega=body[l,12])
        for l,r in enumerate(range(0,n*40,40))]
    return data,rows

def one(args):
    root,cfg,model,key,rec=args
    s,k,a=key
    path=root/k/a
    c=cfg['conditions'][k][s]
    file=path/(s+'-body.npz')
    require((rec['site'],rec['kind'],rec['arm'])==(s,k,a) and rec==e.receipts.read(path/(s+'-run.json'))
        and rec['record']==e.receipts.receipt(path,s,'mask') and rec['pose']==sha(file),'fingerprint')
    with np.load(file) as zz:q=zz['q']
    old=sim.gc.variant.adjust
    def cap(mode,pose,goal,h,start,cmd):
        out=old(mode,pose,goal,h,start,cmd)
        if list(start)==cfg.get('home',[1.2,4.]) and math.dist(pose[:2],start)<=.400000000001:
            norm=math.hypot(*out[:2])
            if norm>.10:out=[out[0]*(.10/norm),out[1]*(.10/norm),out[2]]
        return out
    with patch.object(prev,'pixels',lambda file,t,frames,_:pixels(file,frames,a,c)),patch.object(
        prev,'physical',lambda *args:metrics(q,*args)),patch.object(sim.gc.variant,'adjust',cap):
        rows,steps,photos,ticks=prev.audit((path,dict(cfg,scenario={s:c}),model,s,'mask'))
    r,=rows
    r.update(pose=rec['pose'],source=str(Path('巡检')/k/a/r['source']))
    if k=='reference':require(r['trace']==cfg['reference'][s],'baseline')
    # Keep the old one-stop-only label as a diagnostic. Multiple separately verified recoveries are allowed.
    r['legacy']=r.pop('clean')
    r['clean']=int(r['strict'] and not r['overlap_ms'] and not r['unneeded'] and not r['missed']
        and (r['gap_mm'] is None or r['gap_mm']>0) and r['holds']==r['restarts']
        and (not r['holds'] or r['stopped']) and (not c['target'] or r['episodes']>=1)
        and (k not in ('wall','early','slit','after','jitter') or r['holds']>0))
    r['before_entry']=int(bool(r['clean']) and not r['masked_permit_after260_ms'] and
                          (not r['episodes'] or r['stopped_before']))
    for collection in (rows,steps,photos,ticks):
        for row in collection:row.update(kind=k,arm=a,home_x=cfg.get('home',[1.2])[0])
    return rows,steps,photos,ticks

def verify(root,out,n,full=True):
    cfg,model=design()
    frozen=e.receipts.read(root/'设计.json')
    if not full:cfg['jobs']=frozen['jobs']
    require(cfg==frozen and all(k in [[s,c,a] for s in cfg['entries'] for c in world.CASES for a in world.ARMS]
        for k in cfg['jobs']),'experiment')
    records=e.receipts.read(root/'回执.json')
    jobs=[(root,cfg,model,k,r) for k,r in zip(cfg['jobs'],records,strict=True)]
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,jobs))
    out.mkdir()
    for label,groups in zip(('任务','回执','点检','时序'),zip(*values,strict=True),strict=True):
        data=[r for group in groups for r in group]
        csv_out(out/(label+'.csv'),data)
        print(label,len(data))

if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
