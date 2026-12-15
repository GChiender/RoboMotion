"""Map change and delay enumeration. No simulator ground truth goes into Slot."""
from bisect import bisect_right
from itertools import combinations
from s2r_mapshift.epoch_sweep import analyze, grid, PERIOD
from .clock import Slot

METHODS=('review','atomic','owner')


def observe(initial,changes,stamp):
    revision=bisect_right(changes,stamp)
    return revision,initial^bool(revision%2)


def review(initial,changes,lag,*,uplink=None,owner_age=0,missed=0):
    """Only delivered versions in the prefix through each input timestamp.

    missed is a deliberately broken source: an upstream perception update
    was missed even while the map service received a fresh heartbeat.
    """
    s=Slot('demo',0)
    for t in (0,100,200):
        version,closed=observe(initial,changes,t)
        s.frame(t+100,t,version,'closed' if closed else 'open')
    s.prepare(400,400-lag,*observe(initial,changes,400-lag))
    a=400+(lag if uplink is None else uplink)
    effective=600-owner_age
    return s.commit(('demo',0),a if a<=600 else None,600,effective,
                    *observe(initial,changes,effective-missed))


def scan(job):
    initial,pattern,lag=job
    totals={m:dict(total=0,go=0,replan=0,hold=0,blocked_go=0,stale=0,unnecessary=0)
            for m in METHODS}
    rows={'unchanged':((),),'flip':((i,) for i in PERIOD),'brief':combinations(PERIOD,2)}[pattern]
    for changes in rows:
        result=review(initial,changes,lag)
        # Only score after all candidates have produced their decision.
        truth=analyze(initial,changes,lag)
        truth['owner']=result['decision']
        invalid=lag>100 or truth['truth_revision']!=0
        for name,c in totals.items():
            action=truth[name]
            attempt=action in ('go','replan')
            c['total']+=1
            c[action]+=1
            c['blocked_go']+=int(action=='go' and truth['actual'])
            c['stale']+=int(attempt and invalid)
            c['unnecessary']+=int(not attempt and not invalid)
    hidden={'unchanged':1,'flip':lag,'brief':lag*(lag-1)//2}[pattern] if lag<=100 else 0
    if (totals['review']['go']+totals['review']['replan']!=hidden or
        totals['owner']['go']+totals['owner']['replan']!=int(pattern=='unchanged' and lag<=100)
        or totals['owner']['stale'] or totals['owner']['blocked_go'] or totals['owner']['unnecessary']):
        raise ValueError('combinatorial mismatch')
    return [dict(initial=int(initial),pattern=pattern,lag=lag,method=m,**c) for m,c in totals.items()]


def blind(delay):
    """Failure envelope when a service or the effect consumer is not atomic."""
    # Here lag is the actual client delay 50 ms. Service reads at t=600.
    # Inject each unreported millisecond in the previous or next 100 ms.
    results=[]
    for kind in ('truthfully_old','missed_change','delayed_effect'):
        decisions=blocked=0
        rises=range(601,701) if kind=='delayed_effect' else range(501,601)
        for t in rises:
            rec=review(False,(t,),50,owner_age=delay if kind=='truthfully_old' else 0,
                       missed=delay if kind=='missed_change' else 0)
            now=600+delay if kind=='delayed_effect' else 600
            decisions+=int(rec['decision']=='go')
            blocked+=int(rec['decision']=='go' and t<=now)
        if blocked!=(0 if kind=='truthfully_old' else delay):
            raise ValueError('hidden transition count')
        results.append(dict(case=kind,ms=delay,total=len(rises),go=decisions,blocked_go=blocked))
    return results
