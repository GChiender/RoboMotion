"""Causal contrasts in the simulator. Only sample-aligned observations in hardware."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import sys
import numpy as np
from s2r_driveclock.steps import detect
from .segment import prepare,records,extract,require,check,output,real,WHEELS,MS,STEP,BASE
from .grid import load,error

def onset(t,diff,sign):
    # Contrast has exact zero before the change, no slope subtraction.
    hit=(t>=0)&(t<16*MS)&(diff*sign>.05)
    found=np.flatnonzero(hit[:-1]&hit[1:])
    return int(t[found[0]]) if len(found) else None

def quantify(s,arm,full,none,j):
    minus=s.run(arm,cut=(j,'without'))
    alone=s.run(arm,cut=(j,'only'))
    due=int(s.clock.searchsorted(s.stamp+round(arm[0]*MS)))
    applied=int(s.clock[due]-s.stamp)
    require(np.array_equal(full[:due+1],minus[:due+1]) and
            np.array_equal(alone[:due+1],none[:due+1]),'response before intervention')
    direct=(full-minus)[s.index,j]
    isolated=(alone-none)[s.index,j]
    other=(minus-none)[s.index,j]
    t=s.t
    sign=np.sign(s.delta[j])
    y=full[s.index,j]
    real_edge=detect(t,s.real[:,j],0,sign)
    sim_edge=detect(t,y,0,sign)
    crossed=round(sim_edge[1]*MS) if sim_edge else None
    seen=round(real_edge[1]*MS) if real_edge else None
    first=onset(t,direct,sign)
    own=onset(t,isolated,sign)
    require(all(d is None or d>applied for d in [first,own]),'impossible edge')
    origin=detect(t,minus[s.index,j],0,sign)
    prev=round(origin[1]*MS) if origin else None
    key='missing' if crossed is None else ('before' if crossed<=applied else 'prior' if prev is not None and prev<=crossed else
         'unresolved' if first is None or first>crossed else 'consistent')
    joint=s.mask
    return dict(clip=s.name,event_ns=s.stamp,axis=WHEELS[j],lag=arm[0],tau=arm[1],
        delta=s.delta[j],applied_ns=applied,real_ns=seen,sim_ns=crossed,without_ns=prev,tag=key,direct_ns=first,
        isolated_ns=own,other_ns=onset(t,other,sign),interaction_rmse=real.rms((direct-isolated)[joint]),
        own_rmse=real.rms(direct[joint]),other_rmse=real.rms(other[joint]))

def worker(job):
    case,roster,best,subset=job
    rows=[]
    windows=[]
    time=defaultdict(list)
    for s in prepare(case):
        if subset and s.name!=subset:continue
        for arm in roster:
            y=s.run(arm)
            delta=error(s,y)
            cold=error(s,s.run(arm,True)) if arm[1] else delta
            contrast=arm in ((0,0),best)
            if contrast:none=s.run(arm,cut=(0,'none'))
            for j in s.ids:
                if contrast:rows.append(quantify(s,arm,y,none,j))
                e=delta[:,j].copy()
                b=cold[:,j].copy()
                windows.append(dict(clip=s.name,axis=WHEELS[j],event_ns=s.stamp,lag=arm[0],tau=arm[1],
                     sq=float(e@e),zero_initial_sq=float(b@b),n=len(e)))
                for ns,d in zip(s.t[s.mask],e,strict=True):
                    time[s.name,*arm,int(ns//(2*MS))].append(d)
    print(subset or case[0],len(windows),len(rows),flush=True)
    return windows,rows,[dict(clip=k,lag=d,tau=u,bin_start_ms=i*2,n=len(values),rmse=real.rms(np.array(values)))
                         for (k,d,u,i),values in time.items()]

def summaries(windows,rows):
    bins=defaultdict(list)
    phases=defaultdict(list)
    for data,bucket in [(windows,bins),(rows,phases)]:
        for e in data:
            for group in ['all',e['axis']]:
                bucket[e['clip'],e['lag'],e['tau'],group].append(e)
    scores=[]
    for (k,d,t,j),values in bins.items():
        n=sum(e['n'] for e in values)
        reference=dict(clip=k,lag=d,tau=t,axis=j,events=len(values),samples=n)
        metrics={field:(sum(e[name] for e in values)/n)**.5 for name,field in
                [('sq','rmse'),('zero_initial_sq','cold_rmse')]}
        scores.append(dict(**reference,**metrics))
    effects=[]
    for (k,d,t,j),events in phases.items():
        r=dict(clip=k,lag=d,tau=t,axis=j,events=len(events))
        for tag in ('missing','before','prior','unresolved','consistent'):
            r[tag]=sum(e['tag']==tag for e in events)
        for field in ('real','sim','direct','isolated','without','other'):
            v=[e[field+'_ns']/MS for e in events if e[field+'_ns'] is not None]
            r[field+'_hits']=len(v)
            r[field+'_p50']=np.median(v) if v else None
        effects.append(r)
    return scores,effects

def run(fit,dest,n):
    check()
    best,pure,filtered=load(fit)
    roster=sorted({(0,0),best,pure,filtered})
    jobs=[(None,roster,best,'D'+str(i)) for i in range(7,11)]
    jobs.extend((extract(*job),roster,best,None) for job in records()[0])
    with ProcessPoolExecutor(n) as pool:done=list(pool.map(worker,jobs))
    windows,rows,curves=[[v for result in done for v in result[i]] for i in range(3)]
    scores,effects=summaries(windows,rows)
    old={(v['clip'],v['axis'],int(v['event_ns'])):v for v in real.load_rows(BASE/'迁移/逐次.csv') if float(v['lag'])==0}
    require(len(old)==6363 and len(old)*len(roster)==len(windows),'coverage')
    for e in windows:
        if (e['lag'],e['tau'])==(0,0):
            ref=old[e['clip'],e['axis'],e['event_ns']]
            require(float(ref['sq'])==e['sq'] and int(ref['n'])==e['n'],'physical control')
    for e in rows:
        ref=old[e['clip'],e['axis'],e['event_ns']]
        require(e['real_ns']==(round(float(ref['real_ms'])*MS) if ref['real_ms'] else None),'response drift')
    dest.mkdir(exist_ok=False)
    for label,entries in [('波形',scores),('时段',curves),('窗口',windows),('分离',effects),('单轮',rows)]:output(dest,label,entries)
    print('MATCH',len(old),len(windows),len(rows))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
