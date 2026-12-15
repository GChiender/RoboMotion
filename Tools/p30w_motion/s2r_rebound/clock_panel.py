"""Replay actual archived first-station RGB decisions on a virtual network."""
import json
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from s2r_mapshift.epoch import EpochGate
from s2r_mapshift.epoch_current import decide_current
from s2r_mapshift.epoch_physical import review_one
from s2r_mapshift.source import HERE as PREVIOUS,read,require,sha
from .clock import Slot
from .clock_sweep import METHODS

LAGS=(0,1,10,50,99,100,101,150)
FAULTS=('clean','version','same_value','stale','offline','position','cancel','moving','job')


def examine(last,key,start,lag,captures,snap):
    """Consume only the current group of three observations and arrived map data."""
    candidate=Slot(key,start)
    cached=EpochGate()
    exact=EpochGate()
    for r in captures:
        args=(r['ms']+100,r['ms'],r['version'],r['reading'])
        candidate.frame(*args)
        cached.frame(*args)
        exact.frame(*args)
    candidate.prepare(start+400,*snap(start+400-lag))
    result=candidate.commit((key,start),start+400+lag,last,*snap(last))
    at=snap(last-lag)
    return candidate,dict(review=cached.decide(last,*at),atomic=decide_current(exact,last,*at),owner=result)


def transfer(slot,snap,events,idx=-1,fault='clean'):
    """Overlay one hypothetical newly observed fault at one scheduler check."""
    count=0
    for i,e in enumerate(events):
        now=e['ms']
        stamp,v,b=snap(now)
        online=localized=True
        if i==idx:
            if fault=='version':
                v+=1
                b=not b
            elif fault=='same_value':v+=2
            elif fault=='stale':stamp-=1
            elif fault=='offline':online=False
            elif fault=='position':localized=False
            elif fault=='cancel':slot.cancel()
            elif fault=='moving':e=dict(e,stopped=False)
            elif fault=='job':e=dict(e,job='different')
            else:raise ValueError('unknown overlay')
        count+=int(slot.follow(now,stamp,v,b,e,online=online,localized=localized))
    return count


def replay(ref):
    site,mode=ref['site'],ref['mode']
    folder=PREVIOUS/'实跑'/f'{site}_{mode}'
    # Reread original RGB pixels, control and sensor timelines using the prior verifier.
    receipt,rounds=review_one(folder)
    require({k:str(v) for k,v in receipt.items()}==ref,'receipt mismatch')
    doc=json.loads((folder/'log.json').read_text())
    old=doc['events'][0]['job']
    changes=[e[0] for e in doc['changes']]
    end=doc['boards'][0]['start']+300 if mode=='stale' else doc['ms']
    def snap(t):
        stamp=min(t,end)
        v=bisect_right(changes,stamp)
        return stamp,v,v==1
    boards=doc['boards']
    records=[]
    references=[]
    for lag in LAGS:
        successes=dict.fromkeys(METHODS,0)
        mismatch=dict.fromkeys(METHODS,0)
        for j,row in enumerate(boards):
            start=row['start']
            last=row['ms']
            slot,outputs=examine(last,old,start,lag,row['captures'],snap)
            if lag==0:
                require(outputs['atomic']['decision']==row['decision'],'historical rule')
            for method in METHODS:
                value=outputs[method]['decision']
                successes[method]+=int(value!='hold')
                mismatch[method]+=int(row['decision']!=value)
            # No grant prediction. Only check whether an existing handoff retains support.
        release=receipt['next_grant']
        accepted=0
        if release>=0:
            steps=[e for e in doc['events'] if last<=e['ms']<=release]
            require(steps[-1]['status']=='ACCEPTED','trace handoff')
            accepted=transfer(slot,snap,steps)
        for method in METHODS:
            references.append(dict(site=site,mode=mode,method=method,lag=lag,rounds=len(boards),
                matching=int(not mismatch[method]),differences=mismatch[method],nonhold=successes[method],
                old_next_grant=release,matched_grant=int(release>=0 and not mismatch[method]),
                first=receipt['first'],delay_if_matched_ms=release-receipt['first'] if release>=0 and not mismatch[method] else -1,
                audited=accepted if method=='owner' else -1,log_sha=ref['log_sha']))
        if release>=0:
            require(accepted==int(lag<=100),'handoff eligibility')
    if receipt['next_grant']>=0:
        for fault in FAULTS:
            # At each of the actual observed ticks replace one input, then feed the
            # rest unchanged. No authority may revive after the first veto.
            indices=range(len(steps)) if fault!='clean' else [-1]
            approved=0
            for idx in indices:
                slot,_=examine(last,old,start,50,row['captures'],snap)
                approved+=transfer(slot,snap,steps,idx,fault)
            records.append(dict(site=site,mode=mode,lag=50,condition=fault,trials=len(indices),passed=approved,
                                grant=receipt['next_grant'],log_sha=ref['log_sha']))
    return references,records,len(rounds)


def matrix():
    folder=PREVIOUS.parent/'epoch/正式'
    jobs=read(folder/'五类物理工单.csv')
    require(len(jobs)==len({(x['site'],x['mode']) for x in jobs})==150,'panel')
    with ProcessPoolExecutor(4) as p:
        results=list(p.map(replay,jobs))
    require(sum(x[2] for x in results)==510,'round count')
    rows=[r for x in results for r in x[0]]
    faults=[r for x in results for r in x[1]]
    require(len(faults)==118*len(FAULTS) and all(r['passed']==int(r['condition']=='clean') for r in faults),'accepted stale')
    stats=[]
    for method in METHODS:
        for lag in LAGS:
            group=[r for r in rows if r['lag']==lag and r['method']==method]
            require(len(group)==150,'coverage')
            matching=[r for r in group if r['matched_grant']]
            stats.append(dict(method=method,lag=lag,jobs=len(group),matched=sum(r['matching'] for r in group),
                rounds=sum(r['rounds'] for r in group),diff=sum(r['differences'] for r in group),
                nonhold=sum(r['nonhold'] for r in group),grant_matches=len(matching),
                followup=sum(r['audited'] for r in group) if method=='owner' else -1,
                total_gap_ms=sum(r['delay_if_matched_ms'] for r in matching)))
    return rows,faults,stats
