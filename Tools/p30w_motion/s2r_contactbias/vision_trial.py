from dataclasses import dataclass
import numpy as np
from .vision_gate import Guard,Image
from .vision_trigger import emit,CASES,OFFSETS,require
from .vision_camera import depth

@dataclass(frozen=True)
class Rig:
    scope:str
    onset:int
    clear:dict
    block:dict
    narrow:dict

ORIGIN={'a':1597,'b':2687}
METHODS={'single':({'a':0},'relay'),'clock_a':({'a':0},'clock'),
         'sync':({'a':0,'b':0},'clock'),'relay':(OFFSETS,'relay'),
         'pixels':(OFFSETS,'pixels'),'stagger':(OFFSETS,'clock'),'tolerant':(OFFSETS,'clock2')}
HAZARDS=CASES+('blink','between','relabeled','full_relabel','sequence_only','time_only',
               'counter_reset','one_live','blocked','behind_veil','ack_changed')
FREE=('healthy_static','healthy_noise','healthy_pair','jitter1','jitter3','loss_b','loss_a',
      'stale_b','drop_one','wrong_job','invalid','late_a','late_b','stuck_free','pose_lost')
CONDITIONS=HAZARDS+FREE

def make_guard(r,method,start):
    clock,policy=METHODS[method]
    return Guard(r.scope,start,clock,{k:p.shape for k,p in r.clear.items()},policy,ORIGIN)

def produce(r,case,t,clock):
    """Environment side. Build independent exposures. No class or episode flags in Image."""
    onset=r.onset
    if case in CASES:
        result=emit(case,t,onset,clock,r.clear,r.block,r.scope,ORIGIN)
    else:
        result={}
        for k,d in clock.items():
            cap=t-20-d
            active=cap>=onset
            scope=r.scope
            sensor=cap
            serial=ORIGIN[k]+cap//20
            ready=cap+20
            data=r.clear[k]
            if active:
                a=k=='a'
                if (case=='loss_'+k or (case=='drop_one' and a and cap==onset)):continue
                if case=='wrong_job':scope='different'
                if (case=='blocked' or (case=='blink' and 1<=cap-onset<11)
                        or (case=='one_live' and not a)):data=r.block[k]
                if case=='between':data=r.narrow[k]
                if case in ('relabeled','stuck_free') or (case=='one_live' and a):
                    sensor=onset-20+d
                    serial=ORIGIN[k]+sensor//20
                if case=='sequence_only':serial-=1
                if case=='time_only':sensor-=20
                if case=='counter_reset':serial=0
                if case in ('invalid','behind_veil'):data=np.zeros_like(data)
                if case=='jitter1':sensor+=1
                if case=='jitter3':sensor-=3
                if case=='late_'+k:ready+=1
                if case=='stale_b' and not a:cap-=20
            result[k]=Image(scope,k,cap,sensor,serial,ready,data)
    return result

def with_noise(img,case,onset):
    from dataclasses import replace
    # Independent measurement noise. Preserve exact duplicates in a healthy static
    # stream and in relabeled, repeatedly transmitted old images.
    if not img.data.any():return img
    seed=img.hw
    if img.capture>=onset:
        if case=='healthy_static':seed=onset
        if case=='healthy_pair':seed=onset+40*((img.capture-onset)//40)
        if case=='full_relabel':seed=onset-20+(img.capture%20)
    rng=np.random.default_rng(seed*2+int(img.view=='b'))
    noise=rng.integers(-5,6,size=img.data.shape,dtype=np.int16)
    return replace(img,data=(img.data+noise).astype(np.uint16))

def exercise(r,method,case):
    guard=make_guard(r,method,r.onset-40)
    restarts=0
    for now in range(r.onset-20,r.onset+121,20):
        frames=produce(r,case,now,guard.offsets)
        # After the third affected tick, present healthy packets. A revoked
        # review must not revive on seeing a healthy image.
        if now>r.onset+60:
            frames=produce(r,'healthy_noise',now,guard.offsets)
        if guard.stop<0:
            frames={k:with_noise(p,case if now<=r.onset+60 else 'healthy_noise',r.onset) for k,p in frames.items()}
        changed=case=='ack_changed' and now==r.onset+20
        failed=case=='pose_lost' and now==r.onset+20
        decision=guard.advance(now,frames,revision=2 if changed else 0,valid=not failed)
        if decision=='continue' and guard.stop>=0:restarts+=1
    onset=r.onset+int(case=='blink')
    danger=case in HAZARDS
    return dict(method=method,case=case,hazard=int(danger),onset_ms=onset,
                view=guard.view or '-',capture_ms=guard.capture,stop_ms=guard.stop,
                latency_ms=guard.stop-onset if guard.stop>=0 else -1,
                reason=guard.reason or 'no_alarm',miss=int(danger and guard.stop<0),
                extra_hold=int(not danger and guard.stop>=0),restarts=restarts)

def pulse(r,method,phase,duration):
    """One integer-millisecond interval. All decisions still run through Guard."""
    g=make_guard(r,method,r.onset)
    require(all(r.block[k].shape==r.clear[k].shape for k in g.offsets),'projection')
    for t in (r.onset+20,r.onset+40,r.onset+60):
        packets={}
        for k,d in g.offsets.items():
            cap=t-20-d
            active=phase<=cap-r.onset<phase+duration
            frame=(r.block if active else r.clear)[k]
            packets[k]=Image(r.scope,k,cap,cap,ORIGIN[k]+cap//20,cap+20,frame)
        if g.advance(t,packets)=='stop':break
    require(g.reason in ('','occupied'),'not an occupied pixel')
    return g.stop

def rod(extra,dx=0.,dy=0.):
    l,b,u,v,_=extra
    x=round((l+u)*20)/40+dx
    y=round((b+v)*20)/40+dy
    return [x-.0025,y-.0025,x+.0025,y+.0025,1.]
