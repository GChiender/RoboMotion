"""First-station verification retry costs under bounded induced faults."""
from .clock import Slot
from .clock_sweep import observe

STARTS=(0,1000,1800,2600,3400)
SCENARIOS=('stable','transient','brief','closure','receipt','service','missed',
           'stale','cancelled','lost_pose','read_failure','invalid','never','revoke_last')


def retries(case,lag,up):
    """Counterfactual evidence, not images or real-world clearance."""
    if case not in SCENARIOS:
        raise ValueError('unknown scenario')
    changes={'brief':(599,600),'transient':(400,2600),'closure':(599,)}.get(case,())
    for i,t in enumerate(STARTS):
        k=f'trip-{i}'
        first=i==0
        now=t+600
        s=Slot(k,t)
        for offset in (0,100,200):
            v,b=observe(False,changes,t+offset)
            unknown=case=='read_failure' and first and offset==200
            s.frame(t+offset+100,t+offset,v,'unknown' if unknown else 'closed' if b else 'open')
        sent=t+400
        at=sent-lag
        s.prepare(sent,at,*observe(False,changes,at))
        if (first and case=='cancelled') or case=='revoke_last' and i==4:
            s.cancel()
        stamp=now-int(first and case=='stale')
        receipt=sent+up
        missing=receipt>now or (case=='receipt' and first)
        outage=(case=='service' and first) or case=='never' or (case=='revoke_last' and i<4)
        missing_read=case=='missed' and i<2
        state=observe(False,changes,stamp)
        key='wrong' if first and case=='invalid' else k
        result=s.commit((key,t),None if missing else receipt,now,None if missing_read else stamp,*state,
                        online=not outage,localized=not (first and case=='lost_pose'))
        decision=result['decision']
        final=decision=='go' or (decision=='replan' and i==4)
        yield dict(case=case,lag=lag,up=up,attempt=i+1,start=t,client_map=at,
                   request=-1 if missing else receipt,verdict=now,decision=decision,
                   reason=result['reason'],ready=int(final),wait_ms=now-600)
        if final:return


def trial_table():
    parts=[]
    summary=[]
    for case in SCENARIOS:
        for lag,up in [(0,0),(1,1),(50,50),(100,100),(101,101),(50,200),(50,201)]:
            rows=list(retries(case,lag,up))
            last=rows[-1]
            parts.extend(rows)
            summary.append(dict(case=case,lag=lag,up=up,attempts=len(rows),
                terminal=last['decision'],observed=last['verdict'],ready=last['ready'],
                wait_to_review=last['wait_ms'] if last['ready'] else -1))
    return parts,summary
