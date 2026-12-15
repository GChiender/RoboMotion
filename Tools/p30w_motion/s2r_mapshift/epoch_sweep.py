"""Synthetic counterexamples, scored only after the observable decision."""
from bisect import bisect_right
from itertools import combinations

from s2r_obstruction.source import policy
from .epoch import EpochGate
from .epoch_current import decide_current

METHODS=('frozen','fresh','review','atomic')
BRIEF=(0,1,25,50,75,99,100,101,150)
PERIOD=range(300,601)

def situation(initial,changes,stamp):
    version=bisect_right(changes,stamp)
    return version,initial^bool(version%2)

def assess(initial,changes,lag):
    if (type(initial) is not bool or type(lag) is not int or not 0<=lag<=300 or
            any(type(t) is not int or t<300 for t in changes) or
            tuple(changes)!=tuple(sorted(set(changes)))):
        raise ValueError('invalid trial')
    g=EpochGate()
    live=EpochGate()
    word='closed' if initial else 'open'
    for capture in (0,100,200):
        g.frame(capture+100,capture,0,word)
        live.frame(capture+100,capture,0,word)
    map_ms=600-lag
    version,blocked=situation(initial,changes,map_ms)
    out=g.decide(600,map_ms,version,blocked)
    return dict(frozen=policy(word,initial),fresh=policy(word,blocked),
                review=out['decision'],atomic=decide_current(live,600,map_ms,version,blocked)["decision"],
                map_revision=version,observed=int(blocked),reason=out['reason'])

def analyze(initial,changes,lag):
    observed=assess(initial,changes,lag)
    truth_revision,truth=situation(initial,changes,600)
    return dict(initial=int(initial),rise=changes[0] if changes else -1,
                fall=changes[1] if len(changes)>1 else -1,lag=lag,
                truth_revision=truth_revision,actual=int(truth),**observed)

def scan(job):
    """One result per clock/transition/initial condition. Validate counts independently."""
    initial,pattern,lag=job
    totals={kind:dict(total=0,go=0,replan=0,hold=0,blocked_go=0,stale=0,unnecessary=0) for kind in METHODS}
    inputs={'unchanged':((),),'flip':((k,) for k in PERIOD),'brief':combinations(PERIOD,2)}[pattern]
    for changes in inputs:
        out=analyze(initial,changes,lag)
        invalid=bool(out['truth_revision'] or lag>100)
        for kind,counts in totals.items():
            action=out[kind]
            attempt=action in ('go','replan')
            counts['total']+=1
            counts[action if attempt else 'hold']+=1
            counts['blocked_go']+=int(action=='go' and out['actual'])
            counts['stale']+=int(attempt and invalid)
            counts['unnecessary']+=int(not attempt and not invalid)
    expected={'unchanged':1,'flip':301,'brief':45150}[pattern]
    if any(count['total']!=expected for count in totals.values()):
        raise ValueError('coverage')
    # The interval contains lag invisible integer instants. A brief obstruction
    # fully hidden must have BOTH changes in those lag instants.
    hidden={'unchanged':1,'flip':lag,'brief':lag*(lag-1)//2}[pattern] if lag<=100 else 0
    current=totals['review']
    if (current['go']+current['replan']!=hidden or
            current['blocked_go']!=(hidden if pattern=='flip' and not initial else 0) or
            totals['atomic']['stale'] or totals['atomic']['blocked_go']):
        raise ValueError('independent combinatorial count')
    return [dict(initial=int(initial),pattern=pattern,lag=lag,method=kind,**count)
            for kind,count in totals.items()]

def grid():
    return [(initial,pattern,lag) for initial in (False,True) for pattern in ('unchanged','flip','brief')
            for lag in (BRIEF if pattern=='brief' else range(151))]
