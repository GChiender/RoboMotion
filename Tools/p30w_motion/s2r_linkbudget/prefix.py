"""Timing hypotheses for conditional policy replay. No hardware."""
import numpy as np
MS=1_000_000
FIT=('CL2','CL3','CR1','CR2','C184')
BASE=('old',1450)
PANEL=(BASE,)+tuple((model,lag) for model in ('fixed','tracking') for lag in range(1300,1601,25))

def check(value,why):
    if not value:raise ValueError(why)

def nominal_delta(schedule,previous,kind):
    check(kind in ('old','fixed','tracking') and schedule.shape==previous.shape and
          schedule.ndim==1 and schedule.size>0 and np.all(np.diff(schedule)==10*MS) and
          np.all(np.diff(previous)>0) and np.all(previous<schedule) and np.max(abs(previous-schedule+10*MS))<4*MS,'clock')
    return np.clip(previous-schedule+10*MS,-MS,MS) if kind=='tracking' else np.zeros_like(schedule)

def take(stamps,query,lag,maximum):
    check(len(stamps)>0 and np.all(np.diff(stamps)>0) and np.all(np.diff(query)>0) and lag>0,'bad query')
    idx=np.searchsorted(stamps,query-lag*1000)-1
    check(idx.min()>=0 and np.max(query-stamps[idx])<=maximum,'stale input')
    return idx

def select(records,clips=FIT):
    check(clips and set(clips)<=set(FIT) and len(set(clips))==len(clips),'calibration split')
    table={}
    for row in records:
        clip=row['clip']
        spec=(row['model'],row['lag_us'])
        check(clip in clips and spec in PANEL and (clip,spec) not in table and
              0<=row['hits']<=row['n'] and row['n']>0 and (row['ok'] or row['hits']==0),'split or metrics')
        table[clip,spec]=row
    check(len(table)==len(PANEL)*len(clips),'incomplete grid')
    check(all(len({table[k,p]['n'] for p in PANEL})==1 for k in clips),'denominator')
    scores=[(sum(table[k,p]['hits'] for k in clips),p) for p in PANEL if all(table[k,p]['ok'] for k in clips)]
    check(scores,'no valid treatment')
    high=max(s for s,_ in scores)
    ordered=sorted([p for s,p in scores if s==high],key=lambda p:(p!=BASE,p[0]!='fixed',abs(p[1]-1450),p[1]))
    return ordered
