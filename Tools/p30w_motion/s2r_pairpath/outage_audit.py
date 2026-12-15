"""Validate every delivered pair using original C2 gaps, prior guard and real edge10 baseline."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from s2r_async.lease import Fresh,MS,TTL,STEP
from s2r_camloop import audit as prev
from s2r_camloop.timing import HERE as ARCHIVE,timeline,tick
from s2r_newaisle.texture_run import digest,read,require
from s2r_crossdepth.common_score import one,load,first
from .outage_clock import table,as_schedule,START
from .outage_metrics import expiry_ms,rest
from .outage import SITES

HERE=ARCHIVE.parents[1]/'task_p30w_s2r_pairpath/outage'
PRIMARY='dead7ec13cfb994f18f0ad113c33692c1ffab38ab9f81fa61243211cb1d282d0'
EXECUTION='323f6c64534c6ea8c73fb5370044abaed397a7c82265afdac1700eb3e6397dce'

@lru_cache(None)
def archive():
    index=ARCHIVE/'复算/执行.csv'
    require(digest(ARCHIVE.parent/'SHA256SUMS')==PRIMARY and digest(index)==EXECUTION,'parent')
    require((TTL,STEP)==(250*MS,20*MS),'clock gate')
    return {r['site']:r for r in read(index) if r['profile']=='edge10' and r['site'] in SITES}


@lru_cache(None)
def schedule(tag):
    if tag in START:return as_schedule(tag)
    return timeline('edge10')


def wire(tag):
    if tag in START:
        return [(r['serial'],r['stamp'],r['end'],r['margin']) for r in table(tag) if not r['missing']]
    return [(i-1,f,end,m) for i,f,r,d,end,m in schedule(tag).values()]


def clock_only(tag):
    """No motion. Continue queue observation through all C2 arrivals."""
    valid=wire(tag)
    gate=Fresh()
    queue=[(5,-104*MS,-7*MS,2188),*valid]
    fault=prior=last=None
    i=0
    for t in range(0,tick(valid[-1][2])+20,20):
        ready=[]
        while i<len(queue) and queue[i][2]<=t*MS:
            ready.append((*queue[i],(0,0),True))
            i+=1
        v=gate.tick(t*MS,ready)
        if fault is None and v['fault']:
            fault=t
            prior=queue[i-1]
            last=queue[i]
        if fault is not None:require(v['fault']=='image_deadline' and not v['valid'],'clock latch')
    require(fault==expiry_ms(prior[1],prior[3]) and i==len(queue),'threshold')
    return dict(profile=tag,last_seq=prior[0]-6+START[tag],last_stamp_ms=prior[1]/MS,trip_ms=fault,
                age_ms=(fault*MS-prior[1]+prior[3])/MS,next_seq=last[0]-6+START[tag],
                next_ready_ms=last[2]/MS,next_read_ms=tick(last[2]),end_ms=t,
                final_fault=v['fault'],auto_released=int(v['valid']))


def inspect_images(base,tag,site,trace,view,clock,asyncfile,rgb):
    with np.load(clock) as z,np.load(rgb) as imgs,np.load(asyncfile) as bus:
        exp=z['exposure'];pairs=z['pairs'];votes=imgs['clock'];px=imgs['rgb']
        cap=bus['capture'];updates=bus['updates'][30:]
        require(len(bus['gyro'])==len(view)+160,'gyro')
    nt=len(view)
    plan=schedule(tag)
    expected=np.asarray([x for t,x in plan.items() if t<=nt*20],dtype=np.int64)
    when=np.array([t for t in plan if t<=nt*20])
    require(np.array_equal(pairs,expected) and len(exp)==len(votes)==len(px)==len(pairs)*2,'camera register')
    require(np.array_equal(exp[:,3],pairs[:,1:3].ravel()) and np.array_equal(exp[:,[1,2,4,5]],votes)
        and np.array_equal(cap[6:,:4],np.c_[pairs[:,0]-1,when,pairs[:,1],pairs[:,4]])
        and np.array_equal(cap[6:,4:6],votes[:,3].reshape(-1,2)),'renderer storage')
    transport=np.array([(5,-104*MS,-7*MS,2188),*wire(tag)[:len(pairs)]],dtype=np.int64)
    require((np.diff(transport[:,2])>0).all(),'arrival order')
    tns=np.arange(nt+1,dtype=np.int64)*STEP
    chosen=np.searchsorted(transport[:,2],tns,side='right')-1
    actual=transport[chosen]
    age=(tns-actual[:,1]+actual[:,3])/MS
    require(np.array_equal(updates[:,0],tns/MS) and np.array_equal(actual[:,0],updates[:,1])
            and np.array_equal(updates[:,2],age) and np.array_equal(view[:,15:17],updates[:-1,1:3])
            and np.array_equal(view[:,13:15],cap[chosen[:-1]+5,4:6]),'delivered exposure')
    due=first(age+20>250)
    require(first(updates[:,7])==due,'expiry clock')
    if tag in START:require(due==clock_only(tag)['trip_ms'],'passive agreement')
    repeated=0
    if tag=='freeze':
        idx=np.flatnonzero((when>=7900)&(when<9900))
        frames=px.reshape(len(when),2,*px.shape[1:])
        repeated=int(np.count_nonzero(np.all(frames[idx]==frames[idx[0]-1],axis=(1,2,3,4))))
        require(repeated==len(idx)==20 and not np.array_equal(frames[idx[-1]+1],frames[idx[-1]]),'freeze coverage')
    recovered=first((updates[:,0]>due)&(age+20<=250)) if due is not None else None
    return dict(expiry_ms=due,age_recovered_ms=recovered,
            observed_after_recovery_ms=nt*20-recovered if recovered is not None else None,pairs=len(pairs),last_received_serial=int(actual[-1,0]),
            age_at_expiry_ms=float(age[due//20]) if due else None,max_age_ms=float(age.max()),repeated_pairs=repeated)


def trial(root,tag,site,follow=False):
    folder=root/('continued' if follow else '')/tag/'4/ok'/site
    base=folder/'单穿'
    anchor=archive()[site]
    p=folder/anchor['source']
    review=p.with_name('review.json')
    record=load(review)
    event=load(p.parents[1]/'case.json')
    d=load(base/'设计.json')
    b,s,k=d['jobs'][0][:3]
    cfg=d['cases'][b]['cfg']['conditions'][k][s]
    receipt,=load(base/'回执.json')
    require(d['device'] is False and d['window']['device'] is False and s==site==record['layout']
        and d['d_clock']['profile']==tag and event['npz']==digest(p) and event['decision']==digest(review)
        and event['route_sha']==anchor['route_sha'] and event['end']==record['reason'],'episode')
    body=one(base,site+'-body.npz')
    hold=one(base,'hold.npz')
    clock=base/'camera.npz'
    rgb=one(base,site+'-rgb.npz')
    bus=one(base,'async.npz')
    pins=dict(site=site,profile=tag,extended=int(follow),trace=digest(p),design=digest(base/'设计.json'),
           camera=digest(clock),rgb=digest(rgb),async_sha=digest(bus),decision=digest(review),body=digest(body),
           peaks=digest(hold),route=event['route_sha'],archive=anchor['trace'])
    if tag=='edge10':
        old=ARCHIVE/'试验/edge10/4/ok'/site/anchor['source']
        require(digest(old)==anchor['trace'] and all(pins[key]==anchor[key2] for key,key2 in
            [('trace','trace'),('design','design'),('camera','clock_sha'),('rgb','rgb_sha'),('async_sha','bus_sha'),
             ('body','pose'),('peaks','peaks')]),'healthy baseline')
    with np.load(p) as z,np.load(body) as pos,np.load(hold) as h:
        pose=pos['q'];view=z['observations'];cmd=z['command'];mit=z['mit'];req=z['requested'];state=z['plant']
        active=(h['peak_xy'][160:]>.01)|(h['peak_spin'][160:]>.05)
        n=len(cmd)
        require(len(view)==len(active)==n and state.shape==(n,45) and mit.shape==(n,16,6)
           and np.array_equal(pose[::40],np.vstack((z['warm'][-1,:7],state[:1000,:7])))
           and np.isfinite(mit).all() and np.isfinite(state).all(),'plant')
    steps=receipt['friction']['steps']
    require(steps==40*(n+160) and receipt['friction']['arm']=='C05_v100' and receipt['friction']['extra_wheel_steps']==8,'friction')
    cam=inspect_images(base,tag,site,p,view,clock,bus,rgb)
    due=cam['expiry_ms']
    grant=zero=still=delay=braking=None
    fault=first(view[:,18])
    if tag in START:
        require(fault==due and record['reason']=='image_deadline' and event['outcome']=='REVIEW','veto')
        j=due//20
        grant=int(view[j-1,17])
        decision=next(e for e in record['events'] if e['ms']==due)
        require(not decision['permit'] and 'STOP' in decision['effects'] and view[j:,18].all()
           and not req[j:].any() and not view[j:,17].any() and not active[-5:].any(),'latched stop')
        braking,_=prev.brake(cmd[j-1],cmd[j:])
        zero=rest(cmd.any(1),n);still=rest(active,n)
        require(zero is not None and still is not None and max(zero-due,0)==braking,'command ramp')
        delay=max(still-due,0)
    else:require(due is None,'normal clock expired')
    common=None
    if follow:
        original=root/tag/'4/ok'/site/anchor['source']
        with np.load(original) as before:
            count=len(before['command'])
            for key,x in [('plant',state),('mit',mit),('observations',view),('requested',req),('command',cmd)]:
                require(n>count and np.array_equal(x[:count],before[key]),'extended prefix '+key)
            common=count*20
    zone=prev.prefix_zone(pose,cfg)
    m=(len(zone)-1)//40
    inside=zone[:-1].reshape(m,40)
    overlap=.5*int(inside[active[:m]].sum())
    entry=.5*int(np.flatnonzero(zone)[0]) if zone.any() else None
    prior=next((x for x in record['events'] if 'STOP' in x['effects']),None)
    cutoff=n if due is not None else min(n,(cfg['reference']+3999)//20,
                 min((x[1]//20 for x in record['restarts']),default=n))
    authorization=rest(view[:,17],cutoff)
    if due is None:
        zero=rest(cmd.any(1),cutoff)
        still=rest(active,cutoff)
    pair_again=None
    if tag in START:
        ack=clock_only(tag)['next_seq']-START[tag]+6
        pair_again=first(view[:,15]>=ack)
    result=dict(site=site,profile=tag,extended=int(follow),provider=event['mode'],**cam,
        final=event['outcome'],reason=record['reason'],end_ms=n*20,steps=steps,first_stop_ms=prior['ms'] if prior else None,
        first_stop_phase=prior['early_phase'] if prior else None,
        first_stop_person=int(prior['signal']['person']) if prior else None,
        first_stop_occupied=int(prior['signal']['occupied']) if prior else None,
        trip_ms=fault,granted_immediately_before=grant,zero_command_ms=zero,brake_ms=braking,
        still_ms=still,stop_delay_ms=delay,still_tail_ms=cutoff*20-still if still is not None else None,
        permission_ended_ms=authorization,first_next_pair_ms=pair_again,
        still_lead_ms=entry-still if entry is not None and still is not None else None,
        post_pair_observed_ms=n*20-pair_again if pair_again is not None else None,
        held_since_ms=fault if due is not None else None,first_camera_block_ms=first(view[:,11]),
        entry_ms=entry,observed_overlap_ms=overlap if entry is not None else None,
        full_crossing=int(m*20>=cfg['reference']+1440),prefix_ms=common,hit=int(bool(record['hit'])),
        post_trip_grant=int(view[due//20:,17].any()) if due is not None else None)
    return result,pins
