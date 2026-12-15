"""Only simulated observation eligibility. No vehicle, no inferred stopping time."""
from collections import defaultdict
from itertools import product
from statistics import median
from .pair_gate import Guard,wrap
from .pair import pulse,missing,GAPS
from math import degrees

PEAKS=(0.,-.6,.6,-1.5,1.5,-2.,2.,-3.,3.)
RATES=(0.,-.18,.18,-.4,.4)
POLICIES=('agreement','receipt','stamp')

def action(omega,peak,phase,pattern,policy,trace=None):
    # Reference and camera clocks are synchronized. Frame s is available at s,
    # reference at s+100. A lost packet is discarded, never backfilled.
    gate=Guard(policy)
    source={}
    first=opened=latest=observed=hazard=None
    permitted=exposed=after=stale=duration=dropped=holds=0
    before=False
    reason=''
    for t in range(-2400,6000,20):
        vision=anchor=None
        err=degrees(pulse('jitter',t,peak)[1])
        emit=(t-phase)%100==0
        if emit:
            truth=wrap(179.+degrees(omega*max(0,t)*.001))
            source[t]=truth,err
            vision=(wrap(truth+err),)*2
            if t-100 in source:
                old,past=source.pop(t-100)
                if missing(t,pattern):
                    dropped+=1
                else:
                    anchor=(t-100,old)
                    latest=t-100
                    if abs(past)>1.5+1e-10 and observed is None:observed=t
        gate.step(t,vision,anchor)
        if t<0:
            before=gate.open
            if t==-20 and not before:raise ValueError('bad warmup')
            continue
        if before and not gate.open:
            holds+=1
            if first is None:first,reason=t,gate.reason
        if gate.open and not before and opened is None:opened=t
        before=gate.open
        unsafe=abs(err)>1.5+1e-10
        if unsafe:
            if hazard is None:hazard=t
            duration+=20
        if gate.open:
            permitted+=20
            exposed+=20*int(unsafe)
            after+=20*int(unsafe and observed is not None)
            stale+=20*int(t-latest>200)
        if trace is not None:
            trace.append(dict(omega=omega,peak=peak,phase=phase,pattern=pattern,policy=policy,t=t,
                front=vision[0] if emit else None,rear=vision[1] if emit else None,
                ref_stamp=anchor[0] if anchor else None,ref=anchor[1] if anchor else None,
                ref_age=t-latest,err=err,unsafe=int(unsafe),allowed=int(gate.open),reason=gate.reason))
    return dict(rate=omega,peak=peak,phase=phase,pattern=pattern,policy=policy,
         missing=dropped,hazard=hazard,duration=duration,observed=observed,first_hold=first,
         first_cause=reason,first_recovery=opened,holds=holds,end_allow=int(gate.open),
         allowed_ms=permitted,over_ms=exposed,known_over_ms=after,expired_ms=stale)

def collect():
    result=[];trace=[]
    for args in product(RATES,PEAKS,range(0,100,20),GAPS,POLICIES):
        omega,peak,phase,pattern,policy=args
        selected=phase==0 and omega in (-.4,.18) and peak in (0.,2.)
        row=action(*args,trace if selected else None)
        if policy=='stamp':
            if row['known_over_ms'] or row['expired_ms']:raise ValueError('admitted after evidence')
            if row['end_allow']!=(pattern!='lost'):raise ValueError('wrong recovery')
        result.append(row)
    return result,trace

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        peak=abs(r['peak'])
        band='over' if peak>1.5 else 'bound' if peak==1.5 else 'small' if peak else 'zero'
        groups[r['pattern'],band,r['policy']].append(r)
    for (gap,band,policy),group in sorted(groups.items()):
        values=lambda k:[x[k] for x in group if x[k] is not None]
        holds=values('first_hold')
        release=values('first_recovery')
        yield dict(pattern=gap,band=band,policy=policy,jobs=len(group),holds=len(holds),recovered=len(release),
            permitted_final=sum(values('end_allow')),exposed_jobs=sum(v>0 for v in values('over_ms')),
            known_bad_jobs=sum(v>0 for v in values('known_over_ms')),expired_jobs=sum(v>0 for v in values('expired_ms')),
            over_p50=median(values('over_ms')),over_max=max(values('over_ms')),
            known_over_max=max(values('known_over_ms')),expired_max=max(values('expired_ms')),
            first_hold_p50=median(holds) if holds else None,
            first_recovery_p50=median(release) if release else None,
            first_recovery_max=max(release) if release else None,allowed_ms_p50=median(values('allowed_ms')))
