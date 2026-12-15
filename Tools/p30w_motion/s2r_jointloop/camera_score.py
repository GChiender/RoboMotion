"""Slice the full delivery schedule. Every local opportunity is separate from any movement."""
import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from s2r_rgb.inputs import MS,require,write,lines,jsonl,sha
from s2r_recheck.rgb_report import csv_write
from s2r_traction.rgb_gate import Gate
from .camera_release import read_events
from .camera_small import change

PERIODS=(10,20,40,50,60,80,100,120,150,200,250)
TTL=250*MS


def spread(a):
    if not len(a):return None
    x=np.array(a,dtype=np.float64)/MS
    return dict(n=len(x),lo=float(x.min()),p50=float(np.median(x)),p95=float(np.percentile(x,95)),hi=float(x.max()))


def chain(values,stride=1):
    ok=values.copy();n=0
    while np.any(ok):
        n+=1
        ok=ok[stride:] & values[:-n*stride]
    return n


def window(rows,events,period):
    # All integer-millisecond phases: index t % period uniquely identifies a phase.
    ready=np.array([r['ready_ns'] for r in rows],np.int64)
    expiry=np.array([r['stamp_ns']+TTL-r['conversion_ns'] for r in rows],np.int64)
    t=np.arange(ready[0],ready[-1]+1,MS,dtype=np.int64)
    h=period*MS
    current=np.searchsorted(ready,t,'right')
    previous=np.searchsorted(ready,t-h,'right')
    one=current-previous==1
    j=current-1
    fault=np.array(sorted([u for u,_ in events]+[u[0] for r in rows for u in r['early']]),dtype=np.int64)
    hazard=np.searchsorted(fault,t,'right')!=np.searchsorted(fault,t-h,'right')
    valid=np.array([not r['invalid'] and r['strict_links'] for r in rows])[j]
    negative=np.array([not r['alarm'] for r in rows])[j]
    fresh=one & valid & (expiry[j]>=t)
    covered=fresh & (expiry[j]>=t+h)
    can=covered & negative & ~hazard
    return dict(period_ms=period,phases=period,ticks=len(t),repeat=int(np.sum(current==previous)),
            multiple=int(np.sum(current-previous>1)),one=int(one.sum()),fresh=int(fresh.sum()),
            covered=int(covered.sum()),max_covered=chain(covered,period),local_new_clear=int(can.sum()),
            best_run=chain(can,period),continuous=sum(bool(np.all(can[i::period])) for i in range(period)))


def compare(a,b):
    require(len(a)==len(b),'pair count')
    out=Counter()
    for ref,cand in zip(a,b,strict=True):
        require(ref['seq']==cand['seq'] and ref['due']==cand['due'],'identity')
        for x,y in zip(ref['views'],cand['views'],strict=True):
            require(x['sha256']==y['sha256'] and x['camera']==y['camera'],'source change')
            out.update(change(x['full'],y['full']))
            out['first_changed']+=int(x['first']!=y['first'])
            out['full_changed']+=int(x['full']!=y['full'])
        out['pair_lost']+=int(any(v['full']['alarm'] for v in ref['views']) and not any(
                   v['full']['alarm'] for v in cand['views']))
    return out


def diagnostic(raw,rows):
    require(len(raw)==len(rows),'different recordings')
    n=len(rows)
    infer=[r['done']-r['infer'] for r in raw]
    interval=[r['ready_ns']-s['ready_ns'] for r,s in zip(rows[1:],rows)]
    budget=[r['stamp_ns']+TTL-r['conversion_ns']-s['received_ns'] for r,s in zip(rows,rows[1:])]
    data=dict(pairs=n,distinct_images=len({x['sha256'] for r in raw for x in r['views']}),
          hz=(n-1)*1e9/(rows[-1]['stamp_ns']-rows[0]['stamp_ns']),
          delivered_hz=(n-1)*1e9/sum(interval),service_rate_hz=n*1e9/sum(infer),service_ms=spread(infer),
          late_ms=spread([max(v['arr'])-max(v['due']) for v in raw]),
          gpu_queue_ms=spread([v['infer']-max(v['end']) for v in raw]),age_ms=spread([r['age_ns'] for r in rows]),
          age_plus_ms=spread([r['age_ns']+r['conversion_ns'] for r in rows]),
          after_capture_ms=spread([r['received_ns']-r['stamp_ns'] for r in rows]),
          delivery_gap_ms=spread(interval),next_raw_budget_ms=spread(budget),
          alarm=sum(v['alarm'] for v in rows),people_risk=sum(v['people_risk'] for v in rows),
          expired_positive=sum(v['alarm'] and bool(v['invalid']) for v in rows),
          unsafe_links=sum(not r['strict_links'] for r in rows),
          valid=sum(not r['invalid'] and r['strict_links'] for r in rows),
          valid_no_alarm=sum(not r['invalid'] and r['strict_links'] and not r['alarm'] for r in rows),
          reasons=Counter(k for r in rows for k in r['invalid']),
          lead_alarm_ms=spread([v['ready_ns']-min(x[0] for x in v['early']) for v in rows if v['early']]),
          lost_if_first_only=sum(v['people_risk'] and not any(a[1] for a in v['early']) for v in rows))
    for name,delivery in [('ideal_rx',[v['received_ns'] for v in rows]),
                   ('first_side',[min(r['first']) for r in raw]),('full',[r['ready_ns'] for r in rows])]:
        elapsed=[at-r['stamp_ns']+r['conversion_ns'] for r,at in zip(rows,delivery[1:])]
        data[name]=dict(interval_ms=spread(elapsed),over=sum(t>TTL for t in elapsed),total=len(elapsed))
    return data


def run(out):
    rows=jsonl(out/'full.jsonl');raw=jsonl(out/'gpu.jsonl');frames=jsonl(out/'frames.jsonl')
    events=read_events(out)
    require(len(rows)==len(raw)==5301 and len(frames)==10602,'coverage')
    summary=diagnostic(raw,rows)
    base=out.parent/'时效分解01/fused2.jsonl'
    overlap=jsonl(base)
    prior=[dict(x,seq=4473+x['batch'],due=[t+x['origin']-x['base'] for t in x['due']]) for x in overlap]
    for r in prior:
        for v in r['views']:
            v['full']={k:a for k,a in v['full'].items() if k not in ('fallback','ego_valid')}
    delta=compare(prior,raw[4473:5049])
    regions={}
    for name in ('before','main','after','D27','D27_boundary'):
        idx=[i for i,r in enumerate(rows) if r['region']==name]
        if not idx:continue
        regions[name]=dict(first=idx[0],last=idx[-1],n=len(idx),alarm=sum(rows[i]['alarm'] for i in idx),
          people_risk=sum(rows[i]['people_risk'] for i in idx),
          valid=sum(not rows[i]['invalid'] and rows[i]['strict_links'] for i in idx))
    shifts=[v['imu_est_ns']-v['stamp_ns'] for v in frames]
    require(min(shifts)>=0,'optimistic clock')
    summary.update(causal_earlier_ms=spread(shifts),earlier_frames=sum(d>0 for d in shifts),
         transition_absent=[r['seq'] for r in rows if not r['strict_links']],
         skew_ms=spread([r['skew_ns'] for r in rows]),
         dequeue_ms=spread([r['dequeue_ns'] for r in frames]),fused_reference=sha(base),
         prior_change=delta,regions=regions)
    polls=[window(rows,events,h) for h in PERIODS]
    envelope=[]
    for i,r in enumerate(rows[:-1]):
        q=rows[i+1]
        expiry=r['stamp_ns']+TTL-r['conversion_ns']
        envelope.append(dict(previous=i,next=i+1,expires_ns=expiry,
            budget_after_next_rx_ns=expiry-q['received_ns'],budget_after_next_first_ns=expiry-min(raw[i+1]['first']),
            budget_after_next_full_ns=expiry-q['ready_ns']))
    csv_write(out/'handoffs.csv',envelope)
    csv_write(out/'periods.csv',polls)
    # No activation may be inferred from a locally fresh point after a previous stop.
    g=Gate(rows,'early',events)
    status=[g.tick(t) for t in range(rows[0]['ready_ns'],rows[-1]['ready_ns']+20*MS,20*MS)]
    require(g.i==len(rows) and g.k==len(events),'stream left unread')
    summary['gate_20ms']=dict(ticks=len(status),admit=sum(x['admit'] for x in status),events=g.k)
    summary['hashes']={n:sha(out/n) for n in ('full.jsonl','gpu.jsonl','frames.jsonl','faults.csv')}
    write(out/'report.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
    print(polls)


if __name__=='__main__':run(Path(sys.argv[1]))
