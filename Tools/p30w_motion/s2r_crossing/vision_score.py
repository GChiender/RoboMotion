"""Offline annotation independent of pixel inference and controller state."""
from itertools import groupby

def meets(start,delivered):
    return int(delivered is not None and start-delivered>=500)

def first(seq,test,key):
    return next((r[key] for r in seq if test(r)),None)

def episode(meta,seq,start):
    empty=start is None
    rows=[]
    for i in range(1 if empty else 2):
        # Independent event labels. 1.03 m at 0.5, 0.625 or 1.25 m/s, then 1.44 m per crossing.
        on=None if empty else start+i*(1440+1100)
        off=None if empty else on+1440
        segment=seq if empty else [r for r in seq if (0 if i==0 else on)<=r['t_ms']<=off]
        seen=first(segment,lambda r:r['visible_px']>0,'t_ms')
        detected=first(segment,lambda r:r['warning']==1,'delivery_ms')
        unknown=first(segment,lambda r:r['quality']!='ok','delivery_ms')
        lead=None if empty or detected is None else on-detected
        active=[r for r in segment if r['warning'] and (empty or r['delivery_ms']<=off)]
        covered=None if empty else sum(max(0,min(off,r['delivery_ms']+50)-max(on,r['delivery_ms'])) for r in active)
        by_start=None if empty else int(any(r['delivery_ms']<=on<r['delivery_ms']+50 for r in active))
        rows.append(dict(**meta,phase='negative' if empty else ['approach','reverse'][i],
            first_visible_ms=seen,entry_ms=on,exit_ms=off,first_warning_ms=detected,
            first_uncertain_ms=unknown,lead_ms=lead,warning_at_entry=by_start,covered_ms=covered,
            missed=None if empty else int(not active),early=None if empty else meets(on,detected),
            false_warning=int(bool(active)) if empty else None))
    return rows

def score(frames):
    keys=('site','side','variant','case')
    rows=[]
    used=set()
    for k,group in groupby(frames,lambda r:tuple(r[n] for n in keys)):
        seq=list(group)
        if k in used or [r['t_ms'] for r in seq]!=list(range(-250,6101,50)):
            raise ValueError('clock or duplicate')
        if any(r['t_ms']+80!=r['delivery_ms'] for r in seq):
            raise ValueError('delivery')
        used.add(k)
        start={'inbound':2060,'fast':824,'medium':1648,'retreat':None,'empty':None}[k[-1]]
        rows.extend(episode(dict(zip(keys,k)),seq,start))
    return rows

def metrics(events):
    def count(data):
        leads=[r['lead_ms'] for r in data if r['lead_ms'] is not None]
        return dict(events=len(data),misses=sum(r['missed'] for r in data),
                    early=sum(r['early'] for r in data),warned_at_entry=sum(r['warning_at_entry'] for r in data),
                    uncertain=sum(r['first_uncertain_ms'] is not None for r in data),
                    min_lead=min(leads,default=None),max_lead=max(leads,default=None),
                    occupied_ms=sum(r['exit_ms']-r['entry_ms'] for r in data),
                    covered_ms=sum(r['covered_ms'] for r in data))
    negative=[r for r in events if r['phase']=='negative']
    initial=[r for r in events if r['phase']=='approach']
    reverse=[r for r in events if r['phase']=='reverse']
    trials=sorted({(r['variant'],r['case']) for r in initial})
    return dict(approach=count(initial),reverse=count(reverse),
        controls=dict(samples=len(negative),false_alarms=sum(r['false_warning'] for r in negative),
                      uncertain=sum(r['first_uncertain_ms'] is not None for r in negative),
                      duration_ms=len(negative)*(6100+250)),
        factors={v+'_'+c:count([r for r in initial if (r['variant'],r['case'])==(v,c)]) for v,c in trials})

def intervals(seq,hold,review):
    """Released after a continuous hold, never reinterpret old frames."""
    windows=[]
    for r in seq:
        t=r['delivery_ms']
        if review and r['quality']!='ok':
            until=seq[-1]['delivery_ms']+50
        elif r['warning']:
            until=t+50+hold
        else:
            continue
        if windows and t<=windows[-1][1]:
            windows[-1]=(windows[-1][0],max(windows[-1][1],until))
        else:
            windows.append((t,until))
    return windows

def bridge(frames):
    summary={}
    for hold,review in [(0,False),(500,False),(1000,False),(1300,False),(1300,True)]:
        counts=dict(approach=0,reverse=0,negative=0)
        for _,g in groupby(frames,lambda r:tuple(r[n] for n in ('site','side','case','variant'))):
            seq=list(g)
            spans=intervals(seq,hold,review)
            for event in score(seq):
                when=event['phase']
                if when=='negative':
                    counts[when]+=int(bool(spans))
                else:
                    if event['exit_ms']>seq[-1]['delivery_ms']:
                        raise ValueError('short observation')
                    counts[when]+=int(any(s<=event['entry_ms']-500 and e>=event['exit_ms'] for s,e in spans))
        summary[str(hold)+('_review' if review else '')]=counts
    return summary
