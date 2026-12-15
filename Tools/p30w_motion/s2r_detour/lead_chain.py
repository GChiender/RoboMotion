"""Read-only independent offline diagnostic of the 48 phase-shifted challenges."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

NS=1_000_000
N=700                         # 14 s, one row per 20 ms tick
CLOCK=np.arange(N)*20


def need(ok,what):
    if not ok: raise ValueError(what)


def eq(a,b,what):
    if not np.array_equal(a,b): raise ValueError(what)


def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def diff(end,begin):
    if end is not None and begin is not None:
        return round(float(end)-float(begin),6)


def phase(at,sampled,arrived,deny,zero,stable):
    if at is None:return 'clear'
    if at<sampled:return 'before_sample'
    if at<arrived:return 'in_transit'
    if at<deny:return 'before_veto'
    if at==deny:return 'same_tick'
    if at<zero:return 'ramping'
    if at<stable-500:return 'zero'
    if at<stable:return 'stable_window'
    return 'confirmed'


def confirm(low,begin):
    ends=np.flatnonzero(np.convolve(low[begin:].astype(int),np.ones(25,int),'valid')==25)
    need(len(ends)>0,'no stable 500 ms')
    return 20*(int(ends[0])+begin+25)


def ranging(samples):
    """Replay delayed veto. Even a superseded hit vetoes for one update."""
    t,stamp,raw,prev,hit,ok=samples.T
    need((np.diff(t)==20).all() and np.isin(samples[:,2:],[0,1]).all(),'range clock')
    take=t%40==0
    made=t[take]
    sent=made+np.where(made%80==0,60,20)
    loc=sent.searchsorted(t,'right')-1
    last=np.where(loc<0,-999,made[loc])
    known=np.where(loc<0,0,raw[take][loc])
    detections=raw[take]==0
    veto=np.isin(t,sent[detections])
    eq(stamp,last,'range stamp')
    eq(prev,known,'range provenance')
    eq(hit,veto,'range veto')
    eq(ok,known.astype(bool)&~veto&(t-last<=100),'range admission')
    need(detections.any(),'no hit')
    start=int(sent[detections][0])
    return int(made[detections][0]),start,int((sent==start).sum())


def images(x):
    """Recover red target and unknown flags independently from every pixel pair."""
    need(x.dtype==np.uint8 and x.shape[1:]==(54,96,3),'rgb')
    r,g,b=np.moveaxis(x,-1,0)
    reds=((r>165)&(g<94)&(b<94)).sum((1,2))
    raw=np.where((r>=45).sum((1,2))<1728,2,reds>=9)
    side=x[:,:,np.r_[0:12,84:96],:].astype('int16')
    dark=(side.max(-1)<45).sum(1)>=44
    match=(np.abs(side[:,[6,14,22]]-side[:,[47,39,31]])<=18).all((1,3))
    mask=(dark.reshape(-1,2,12).all(2)|(match.reshape(-1,2,12).sum(2)>=10)).any(1)
    return raw,np.where(mask&(raw==0),2,raw),reds


def visual(rgb,clock,cap,cues,ob,onset):
    # The pair's nominal tick belongs to the front image. Rear exposure is 4 ms earlier.
    eq(clock[:,0],np.repeat(np.arange(0,14001,100),2),'pixel ticks')
    eq(clock[:,1],np.arange(282)%2,'pixel order')
    raw,label,reds=images(rgb)
    eq(raw,clock[:,2],'raw RGB')
    eq(label,clock[:,3],'RGB gate')
    need((label<=1).all(),'unexpected masked frame')
    ids,t,stamp,ready,l,r,copies=cap.T
    eq(ids,np.arange(len(t)),'serial')
    eq(t,ids*100-600,'capture')
    eq(stamp,(t-4)*NS,'older exposure')
    need((ready>t*NS).all() and (np.diff(ready)>0).all() and (copies==1).all(),'delivery')
    eq(cap[6:147,4:6].flatten(),label,'delivered code')
    select=np.searchsorted(ready,CLOCK*NS,'right')-1
    eq(ob[:,15],select,'noncausal frame')
    eq(ob[:,13:15],cap[select,4:6],'active camera')
    hits=np.where(cap[:,4:6]==1)
    eq([i for i,_ in cues],hits[0],'cue index')
    early=np.zeros(N,bool)
    for i,at in cues:
        need(t[i]*NS<=at<=ready[i],'cue time')
        tick=(at+20*NS-1)//(20*NS)
        if tick<N:early[tick]=True
    eq(early,ob[:,12],'cue consumption')
    fronts=first(label[::2]==1)
    rears=first(label[1::2]==1)
    f_ms=100*fronts if fronts is not None else None
    r_ms=100*rears-4 if rears is not None else None
    at=min((v for v in (f_ms,r_ms) if v is not None),default=None)
    cue=sent=cue_tick=pair_tick=None
    if at is not None:
        need(onset<=at and cues,'image before appearance')
        i=cues[0][0]
        cue=cues[0][1]
        sent=int(ready[i])
        cue_tick=int(first(early)*20)
        pair_tick=int(first(ob[:,13:15].any(1))*20)
        need(first(ob[:,11])*20==cue_tick,"camera alarm")
        need(i==(at+4)//100+6 and pair_tick==20*((sent+20*NS-1)//(20*NS)),'RGB onset')
    else:need(not cues and not ob[:,11].any(),'invented detection')
    return dict(front_ms=f_ms,rear_ms=r_ms,red_front_max=int(reds[::2].max()),
                red_rear_max=int(reds[1::2].max()),cue_ns=cue,cue_tick_ms=cue_tick,
                pair_ns=sent,pair_tick_ms=pair_tick,pixel_ms=at,
                appearance_to_pixel_ms=diff(at,onset),
                pixel_to_cue_ms=diff(cue/NS if cue else None,at),
                pixel_to_pair_ms=diff(sent/NS if sent else None,at))


def gap(u,v):
    # Rectangle 994 x 616 mm and disk radius 140 mm, no physical contact force.
    a,b=np.abs(u)-.497,np.abs(v)-.308
    return (np.hypot(np.maximum(a,0),np.maximum(b,0))+np.minimum(np.maximum(a,b),0)-.14)*1000


def geometry(q,c):
    """The two passes have opposite direction. Omit the right endpoint of each."""
    need(c['kind']=='sudden' and c['target'] and c['lift']==c['shade']==-1 and
         q.shape==(N*40+1,7) and np.isfinite(q).all(),'world')
    start=c['at']+c['start']
    local=np.arange(len(q))*.5-start
    live=((0<=local)&(local<1440))|((2540<=local)&(local<3980))
    across=c['side']*np.where(local<2540,local-720,3260-local)/1000
    x0,y0,h=c['anchor']
    x=x0+c['distance']*np.cos(h)-across*np.sin(h)
    y=y0+c['distance']*np.sin(h)+across*np.cos(h)
    w,a,b,z=q[:,3:7].T
    heading=np.arctan2(2*(w*z+a*b),1-2*(b*b+z*z))
    co,si=np.cos(heading),np.sin(heading)
    u=(x-q[:,0])*co+(y-q[:,1])*si
    v=(y-q[:,1])*co-(x-q[:,0])*si
    f,l=np.round(u,2),np.abs(np.round(v,2))
    ahead=live&(f>=-.4)&(f<=1.9)
    zone=ahead&(l<=.84)
    sector=zone|(ahead&(f>=.64)&(l<=1.1))
    clearance=np.where(live,gap(u,v),np.inf)
    # Preserve every recorded target position across both crossings. Frozen robot is
    # a geometric diagnostic, not a feasible jump from motion to instantaneous rest.
    X,Y=x[live],y[live]
    def fixed(ms):
        i=int(ms*2)
        dx,dy=X-q[i,0],Y-q[i,1]
        return float(gap(dx*co[i]+dy*si[i],dy*co[i]-dx*si[i]).min())
    return zone,sector,clearance,fixed,(x,y,heading,live)


def projection(q,x,y,heading,live,rgb):
    """Reproject the synthetic marker at the two true exposure clocks, against recorded pixels."""
    f=48/np.tan(np.deg2rad(59))
    pairs=np.arange(200,28001,200)
    counts={}
    for stream,name in enumerate(('front','rear')):
        t=pairs-8*stream
        i=pairs[live[t]]
        t=t[live[t]]
        now=q[i,:2]
        pose=now if not stream else now+.2*(q[i-40,:2]-now)
        theta=heading[i] if not stream else heading[i]+.2*np.angle(np.exp(1j*(heading[i-40]-heading[i])))
        dx=x[t]-pose[:,0]
        dy=y[t]-pose[:,1]
        sign=1-2*stream
        z=sign*(dx*np.cos(theta)+dy*np.sin(theta))-.30
        b=dy*np.cos(theta)-dx*np.sin(theta)
        reach=z>.10
        focus=f/np.maximum(z,.10)
        center=48-sign*focus*b
        left=np.maximum(0,np.trunc(center-.14*focus))
        right=np.minimum(95,np.trunc(center+.14*focus))
        top=np.maximum(0,np.trunc(27-.23*focus))
        bottom=np.minimum(53,np.trunc(27+.23*focus))
        count=np.maximum(0,right-left+1)*(bottom-top+1)*reach
        measured=(rgb[2*(i//200)+stream,:,:,0]==214).sum((1,2))
        eq(measured,count,'marker projection '+name)
        counts.update({name+'_live':len(i),name+'_depth_clipped':int((~reach).sum()),
                       name+'_outside':int((reach&(count==0)).sum()),
                       name+'_small':int(((count>0)&(count<9)).sum()),
                       name+'_hits':int((count>=9).sum())})
    return counts


def static_bound(fixed,onset,deny):
    a=fixed(onset)
    b=fixed(deny)
    # Last 20 ms pose at or before appearance whose fixed footprint misses both passes.
    last=None
    if a<=0:
        last=next((t for t in range(onset//20*20,-1,-20) if fixed(t)>0),None)
    return dict(freeze_onset_mm=a,freeze_deny_mm=b,
                last_positive_tick_ms=last,prior_offset_ms=diff(onset,last))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def array(path,*keys):
    with np.load(path,allow_pickle=False) as z:return tuple(z[k] for k in keys)


def record(path):
    return json.loads(path.read_text())


def load(root,row):
    s,b,k=row['site'],row['branch'],row['kind']
    base=root/b/k/'lookout'
    alert=base/'mask/alert'
    p=root/row['source']
    need(p.is_relative_to(alert) and '..' not in p.parts and p.name=='trace.npz','path')
    f=p.parent.parent
    rec=record(base/(s+'-run.json'))
    need((rec['site'],rec['kind'],rec['arm'])==(s,k,'lookout'),'site')
    result=record(f/'result.json')
    r=rec['record']
    body=base/(s+'-body.npz')
    file=alert/(s+'-rgb.npz')
    tip=alert/(s+'.json')
    need(row['pose']==digest(body)==rec['pose'] and row['trace']==digest(p)==result['npz']==r['trace']
         and digest(file)==r['exposure'] and digest(tip)==r['result'],'receipt')
    for name,h in [('ranges','ranges'),('async','additional'),('hold','proof_sha')]:
        need(digest(f/(name+'.npz'))==result[h],h)
    q,=array(body,'q')
    warm,plant,ob,req,cmd=array(p,'warm','plant','observations','requested','command')
    body20=np.vstack([warm[-1],plant[:N,:13]])
    eq(q[::40],body20[:,:7],'body sequence')
    eq(ob[:N,0],CLOCK,'ticks')
    raw,=array(f/'ranges.npz','samples')
    cap,=array(f/'async.npz','capture')
    rgb,clock=array(file,'rgb','clock')
    xy,spin=array(f/'hold.npz','peak_xy','peak_spin')
    return (q,ob[:N],req[:N],cmd[:N],raw[:N+6],cap[:147],rgb,clock,record(tip)['cue'],
            xy[160:160+N],spin[160:160+N],body20)


def chain(root,row,c):
    q,ob,req,cmd,raw,cap,rgb,clock,cues,xy,spin,body=load(root,row)
    zone,sector,clearance,fixed,world=geometry(q,c)
    optics=projection(q,*world,rgb)
    onset=c['at']+c['start']
    vis=visual(rgb,clock,cap,cues,ob,onset)
    sampled,arrival,batch=ranging(raw)
    eq(raw[6:,0],CLOCK,'scan order')
    eq(raw[6:,2],~sector[:-1:40],'range simulation')
    eq(raw[6:,5],ob[:,10],'range transfer')
    # Actual decisions and commands. The plant measurements follow a 20 ms ramp command.
    deny=20*first(ob[:,7])
    i=deny//20
    need(not ob[i,10:13].any() and arrival==deny and ob[i-1,17] and not ob[i,17]
         and ob[i-1,10] and not ob[:i,11:13].any(),'trigger')
    need(req[i-1].any() and not req[i].any() and cmd[i-1].any(),'braking')
    stop_end=next((j for j in range(i,N) if ob[j,17]),N)
    need(not req[i:stop_end].any(),'release')
    v=np.vstack([np.zeros(3),cmd[:-1]])
    need(np.allclose(cmd,v+np.clip(req-v,[-.02,-.02,-.04],[.02,.02,.04]),rtol=0,atol=1e-12),
         'command ramp')
    zero=(i+first(~cmd[i:stop_end].any(axis=1)))*20
    need(not cmd[zero//20:stop_end].any() and np.all(xy>=0) and np.all(spin>=0),'stop')
    stable=confirm((xy[:stop_end]<=.01)&(spin[:stop_end]<=.05),i)
    stamp=first(zone)*.5
    initial=first(sector)*.5
    visible=first(sector[:-1:40])*20
    need(onset<=initial<=visible<=sampled<=arrival<=deny<=zero<=stable-500,'causality')
    need(first(ob[:,17])*20==3000==first(req.any(1))*20 and ob[150:i,17].all(),'onset')
    need(stop_end*20>=onset+3980,'premature restart')
    need(vis['cue_ns'] is None or vis['cue_ns']>deny*NS,'other veto')
    overlap=float(np.dot(zone[:-1].reshape(-1,40).sum(1)*.5,ob[:,17]))
    cross=first(clearance<=0)
    hit=cross*.5 if cross is not None else None
    impact=phase(hit,sampled,arrival,deny,zero,stable)
    data=dict(appearance_ms=onset,entry_ms=stamp,overlap_ms=overlap,deny_ms=deny,zero_ms=zero,
              stable_ms=stable,gap_mm=float(clearance.min()),intrusion_ms=float((clearance<=0).sum()*.5))
    for key,value in data.items():
        need(abs(value-float(row[key]))<1e-8,'mismatch '+key)
    identity={k:row[k] for k in ('site','branch','kind','trace')}
    seg=[]
    for j,start in enumerate((onset,onset+2540)):
        sl=slice(start*2,(start+1440)*2)
        ix=first(clearance[sl]<=0)
        t=start+.5*ix if ix is not None else None
        def frames(camera):
            exposure=cap[:,1]-4*camera
            return int(cap[(exposure>=start)&(exposure<start+1440),4+camera].sum())
        stopped=None
        if t is not None:
            lo,hi=int(t//20)-25,int(np.ceil(t/20))
            stopped=int(not cmd[lo:hi].any() and not ob[lo:hi,17].any() and
                        (xy[lo:hi]<=.01).all() and (spin[lo:hi]<=.05).all())
        seg.append(dict(**identity,pass_no=j+1,start_ms=start,hit_ms=t,
                        hit_stage=phase(t,sampled,arrival,deny,zero,stable),
                        hit_after_start_ms=diff(t,start),gap_mm=float(clearance[sl].min()),
                        front_hits=frames(0),rear_hits=frames(1),still500_at_hit=stopped,
                        first_zone_ms=start+first(zone[sl])*.5,
                        occupied_ms=float(zone[sl].sum()*.5)))
    need(hit==next((s['hit_ms'] for s in seg if s['hit_ms'] is not None),None),'contact')
    need(all(sum(part[name] for part in seg)==optics[name] for name in ['front_hits','rear_hits']),'episode frame totals')
    t=hit//20 if hit is not None else None
    # Displacement from the post-step poses, averaged over the last 10 ms before
    # the respective event. Never use a future velocity sample to infer response.
    def speed(at):
        j=int(at*2)
        return float(np.linalg.norm(q[j,:2]-q[j-20,:2])/.01)
    def move(a,b):
        return float(np.linalg.norm(q[int(a*2),:2]-q[int(b*2),:2])*1000)
    return dict(**identity,**data,**vis,**optics,sector_ms=initial,range_raw_ms=visible,
                sampled_ms=sampled,arrival_ms=arrival,arriving_samples=batch,stable_from_ms=stable-500,
                hit_ms=hit,hit_stage=impact,**static_bound(fixed,onset,deny),
                appearance_to_entry_ms=stamp-onset,appearance_to_sample_ms=sampled-onset,
                range_transit_ms=arrival-sampled,arrival_to_deny_ms=deny-arrival,
                appearance_to_deny_ms=deny-onset,deny_to_zero_ms=zero-deny,zero_to_stable_ms=stable-zero,
                deny_to_stable_ms=stable-deny,appearance_to_stable_ms=stable-onset,
                entry_shortfall_ms=stable-stamp,deny_entry_lead_ms=stamp-deny,
                deny_deadline_ms=stamp-(stable-deny),earlier_appearance_ms=stamp-(stable-onset),
                deny_shift_ms=deny-20*int((stamp-(stable-deny))//20),
                hit_after_raw_ms=diff(hit,visible),hit_after_sample_ms=diff(hit,sampled),
                hit_after_start_ms=diff(hit,onset),hit_after_arrival_ms=diff(hit,arrival),
                hit_after_zero_ms=diff(hit,zero),hit_after_stable_ms=diff(hit,stable),
                hit_after_pixel_ms=diff(hit,vis['pixel_ms']),
                hit_after_cue_ms=diff(hit,vis['cue_ns']/NS if vis['cue_ns'] else None),
                body_speed_deny_mps=speed(deny),body_speed_zero_mps=speed(zero),
                body_speed_hit_mps=speed(hit) if hit is not None else None,
                displacement_deny_zero_mm=move(deny,zero),displacement_zero_stable_mm=move(zero,stable),
                cmd_at_hit_mps=float(np.linalg.norm(cmd[int(t),:2])) if t is not None else None,
                pre_hit_speed_mps=float(np.linalg.norm(body[int(t),7:9])) if t is not None else None),seg
