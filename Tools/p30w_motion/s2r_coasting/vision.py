"""Chronological warning ledger and sensor cadence limits. No release or robot API."""
from bisect import bisect_right
from itertools import groupby
from pathlib import Path
import csv

import numpy as np

from s2r_coast import fresh as old
from s2r_coast.fresh_audit import audit,ok,pct,rolling
from s2r_rgb.inputs import MS, require, jsonl, sha
from s2r_traction.rgb_gate import STEP, TTL, Gate

PREV=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coast/fresh'
PREV_SHA='f0dac264509a2b97e640358d8006b49001b49aa1119d4f8e5ab80efde97c8078'
FAULT_SHA='6da46e05350d80c80c87c4692bd070e05ce071034c3368c3e85ab4ef7f2e2c36'


class AlarmBook:
    """Positive-only evidence. No negative or expired result can erase a review flag."""
    def __init__(self):
        self.t=-1
        self.alarm=False
        self.person=False
        self.until=-1

    def step(self,t):
        require(t>=self.t and t>=0,'warning clock reversal')
        self.t=t

    def publish(self,t,expires,alarm,person):
        self.step(t)
        require(type(alarm) is bool and type(person) is bool,'missing observation')
        self.alarm |= alarm or person
        self.person |= person
        if alarm or person:self.until=max(self.until,expires)

    def status(self,t):
        self.step(t)
        return self.alarm,self.person,t<=self.until


def period_windows(receipts,expiry):
    rx=np.array(receipts,dtype=np.int64)
    edge=np.array(expiry,dtype=np.int64)
    require(len(rx)==len(edge)>1 and np.all(np.diff(rx)>0) and np.all(np.diff(edge)>0),'pair order')
    slack=edge[:-1]-rx[1:]
    return dict(windows=len(slack),gap_250=int(sum(slack<0)),gap_230=int(sum(slack<STEP)),
                worst_headroom_ms=float(slack.min()/MS),p50_headroom_ms=pct(slack/MS),
                p50_rx_period_ms=pct(np.diff(rx)/MS))


def ceiling(anchors):
    receipts=[max(v['host_ns'] for v in pair) for pair in anchors]
    exp=[old.deadline(pair) for pair in anchors]
    out=period_windows(receipts,exp)
    times=np.arange(receipts[0],receipts[-1],MS,dtype=np.int64)
    i=np.searchsorted(receipts,times,side='right')-1
    for reserve in (0,STEP):
        available=times+reserve<=np.asarray(exp)[i]
        out[str((TTL-reserve)//MS)]=dict(covered_pct=round(float(100*available.mean()),4),
             continuous_phases=sum(int(available[p::20].all()) for p in range(20)))
    least=int(min(len(times[p::20]) for p in range(20)))
    out.update(pairs=len(receipts),minimum_ticks=least,
               observed_hz=round((len(receipts)-1)*1e9/(receipts[-1]-receipts[0]),6))
    return out


def faults(start,end):
    path=old.VISION/'本台图像时序01/faults.csv'
    require(sha(path)==FAULT_SHA,'telemetry')
    out=[]
    with path.open(encoding='utf-8-sig') as f:
        for event in csv.DictReader(f):
            at=int(event['at_ns'])
            if start<=at<=end:
                trigger=(int(event['prev_host_ns'])+int(event['cap_ns'])+1
                         if event['kind'].endswith('_rx') else int(event['host_ns']))
                require(at==trigger,'future telemetry')
                out.append((at,event['kind']))
    return sorted(out)


def evidence(rows,taps,anchors):
    """No reference output or truth available here. Validate tap timing and pair identity."""
    by_seq={}
    for t in taps:by_seq.setdefault(t[0],[]).append(t)
    signals=[]
    full=[]
    drops=[]
    data=[]
    prev_i=prev_t=None
    for i,(r,pair) in enumerate(zip(rows,anchors,strict=True)):
        exp=r['expiry']
        seq=r['sequence']
        q=dict(sequence=seq,action=r['action'],source_ns=min(v['raw_estimate_ns'] for v in pair),
               expiry_ns=exp,dispatch_ns=r['dispatch'],done_ns=None,first_warning_ns=None,
               first_person_ns=None,full_warning=None,full_person=None,timely=None,eligible=None,
               direct_warning=None,tapped=None)
        data.append(q)
        if 'done' not in r:
            drops.append((r['dispatch'],'dropped'))
            continue
        at=r['done']
        warning=any(v['alarm'] for v in r['full'])
        person=any(v['near'] or v['uncertain'] for v in r['full'])
        early=[]
        if taps:
            notes=by_seq.pop(seq)
            require([a[1] for a in notes]==[0,1] and r['infer']<=notes[0][2]<=notes[1][2]<=at,'clock')
            for _,j,ts,a,b in notes:
                require(a in (0,1) and b in (0,1),'risk')
                if a or b:
                    signals.append((ts,seq,exp,bool(a),bool(b),'tap',j))
                    early.append((ts,bool(b),old.f.CAMS[j]))
        signals.append((at,seq,exp,warning,person,'full',-1))
        good=ok(pair)
        issues=[]
        if not good:issues.append('telemetry')
        if i!=(prev_i+1 if prev_i is not None else 0):issues.append('sequence')
        if prev_t is not None and at-prev_t>TTL:issues.append('gap')
        if at>exp:issues.append('expired')
        times=[x[0] for x in early]+([at] if warning or person else [])
        near=[x[0] for x in early if x[1]]+([at] if person else [])
        q.update(done_ns=at,first_warning_ns=min(times,default=None),first_person_ns=min(near,default=None),
                 full_warning=int(warning),full_person=int(person),timely=int(at<=exp),eligible=int(not issues),
                 direct_warning=int(any(t<=exp for t in times)),tapped=int(bool(early)))
        full.append(dict(ready_ns=at,batch=i,seq=seq,early=early,strict_links=good,invalid=issues,
                         age_ns=TTL+at-exp,conversion_ns=0,people_risk=person,alarm=warning))
        prev_i,prev_t=i,at
    require(not by_seq and all(a[0]<=b[0] for a,b in zip(signals,signals[1:])),'orphan tap')
    return full,signals,drops,data


def tick_rows(full,signals,drops,faults,start,end):
    """Phase-zero strict gate plus retained alarms. Callers cannot pass a positive clearance."""
    gate=Gate(full,'early',sorted(faults+drops))
    book=AlarmBook()
    i=0
    rows=[]
    for t in range(start,end,STEP):
        event=gate.tick(t,False)
        seen=person=False
        while i<len(signals) and signals[i][0]<=t:
            ts,_,exp,a,b,*_=signals[i]
            book.publish(ts,exp,a,b)
            seen |= a or b
            person |= b
            i+=1
        latched,risk,recent=book.status(t)
        require((event['block'] or event['person'])==seen and event['person']==person and not event['admit'],
                'wrong alarm or authority')
        rows.append(dict(t_ms=(t-start)//MS,observations=len(event['full']),warning=int(seen),
                         person=int(person),latched=int(latched),person_latched=int(risk),recent=int(recent),
                         flags='|'.join(event['issues']),stop=int(not event['admit']),admit=int(event['admit'])))
    require(i==len(signals) and gate.k==len(gate.faults),'missing tail')
    return rows


def coverage(data,start,end,faults):
    """Independent per-millisecond comparison; it is not a permissive substitute for the gate."""
    ticks=np.arange(start,end,MS,dtype=np.int64)
    out=np.asarray([r['done_ns'] or r['dispatch_ns'] for r in data])
    idx=np.searchsorted(out,ticks,side='right')-1
    prev=np.searchsorted(out,ticks-STEP,side='right')-1
    slack=np.array([r['expiry_ns'] for r in data])[idx]-ticks
    eligible=(idx>=0)&np.array([bool(r['eligible']) for r in data])[idx]
    carry=eligible&(slack>=0)
    reserve=eligible&(slack>=STEP)
    fault_t=np.asarray([x[0] for x in faults],dtype=np.int64)
    stable=np.searchsorted(fault_t,ticks,'right')==np.searchsorted(fault_t,ticks-STEP,'right')
    # Every new row delivered in the tick must be well formed and include one complete pair.
    bad=np.cumsum([0]+[int(not q['eligible']) for q in data])
    new=reserve&stable&(idx>prev)&(bad[idx+1]==bad[prev+1])
    result={}
    for tag,active in [('carry',carry),('reserve',reserve),('new',new)]:
        result[tag+'_pct']=round(100*float(active.mean()),4)
        result[tag+'_ticks']=int(active.sum())
        result[tag+'_continuous']=sum(int(active[j::20].all()) for j in range(20))
        result[tag+'_longest']=max(rolling(active[j::20]) for j in range(20))
    return result,(carry.astype('u1')+reserve.astype('u1')*2+new.astype('u1')*4)
