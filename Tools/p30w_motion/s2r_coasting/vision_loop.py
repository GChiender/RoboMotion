"""One signal per gate tick, in-process interlock probes, never a motion interface."""
from contextlib import closing
from s2r_traction.rgb_gate import Gate,STEP,MS
from s2r_rgb.inputs import require
from patrol30.dispatch import Dispatch
from .vision import AlarmBook


def graph(name,timeline):
    """No measured independent clearance. Gate and graph receive only evidence available by t."""
    prev=None
    rows=[]
    with closing(Dispatch('dry_'+name,':memory:')) as d:
        for r in timeline:
            t=r['t_ms']
            state=(bool(r['latched']),bool(r['person_latched']),not bool(r['flags']))
            if t%200 and state[:2]==prev[:2]:continue
            prev=state
            alarm,person,healthy=state
            g=d.tick(t,True,occupied=alarm,person=person,visible=False,healthy=healthy,clearance_confirmed=False)
            require(not g['permit'] and 'EXECUTE' not in g['effects'],'unsafe graph transition')
            rows.append(dict(test=name,t_ms=t,warning=int(alarm),person=int(person),
                    status=g['status'],reason=g['reason'],effects='|'.join(g['effects']),permit=int(g['permit'])))
    return rows


FAULTS=('tap_then_negative','expired_positive','no_new','age','missing_peer','gap',
        'clock','lost_link','telemetry','no_clearance','uncertain','drop','manual_review')


def probe(case,phase):
    require(case in FAULTS and 0<=phase<20,'case')
    rows=[]
    start=phase*MS
    fault=220*MS
    faults=[]
    for k in range(166):
        at=STEP*k
        hit=at==fault
        if hit and case in ('no_new','drop'):
            if case=='drop':faults.append((at,'dropped'))
            continue
        if hit and case in ('lost_link','telemetry','manual_review'):faults.append((at,case))
        alarm=hit and case=='expired_positive'
        person=hit and case=='uncertain'
        age=260 if alarm else 231 if hit and case=='age' else 130
        early=[(at,True,'video0')] if hit and case=='tap_then_negative' else []
        bad=[case] if hit and case in ('missing_peer','clock') else []
        rows.append(dict(ready_ns=at,batch=k,seq=k+int(hit and case=='gap'),early=early,
            strict_links=True,invalid=bad,age_ns=age*MS,conversion_ns=0,people_risk=person,alarm=alarm))
    gate=Gate(rows,'early',faults)
    book=AlarmBook()
    recovered=0
    challenge_status=None
    with closing(Dispatch('verify',':memory:')) as d:
        for k in range(166):
            t=start+STEP*k
            evidence=not (k==11 and case=='no_clearance')
            event=gate.tick(t,evidence)
            if event['block'] or event['person']:
                book.publish(t,t-MS if case=='expired_positive' else t+100*MS,event['block'],event['person'])
            latch,person,recent=book.status(t)
            if t<fault:require(event['admit'],'warmup gate')
            else:require(not event['admit'],'gate re-enabled itself')
            if k==11 and case in ('tap_then_negative','expired_positive','uncertain'):
                require(latch and (case!='expired_positive' or not recent),'warning lost')
            if k not in (0,10) and (k<11 or (k-11)%10):continue
            g=d.tick(k*20+phase,k!=11,person=person,occupied=latch,healthy=not event['invalid'],
                     connected=not (k==11 and case=='lost_link'),visible=evidence,
                     clearance_confirmed=evidence and event['admit'])
            if k==10:require(g['permit'],'no positive control')
            if k==11:
                challenge_status=g['status']
                require('STOP' in g['effects'],'no denial')
            if k>11:recovered+=1
            if k>=11:require(not g['permit'] and 'EXECUTE' not in g['effects'],'post-fault graph permit')
    return dict(case=case,phase=phase,delay_ms=phase,before=1,first_stop=challenge_status,
                clean_retries=recovered,permit_after_fault=0,alarm_review=int(latch))
