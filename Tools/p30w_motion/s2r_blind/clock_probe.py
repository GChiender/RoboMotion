"""Replay frozen dual-camera decisions, then bound *same-record* windows.

The strict native replay is never reset. The window sweep is an offline
diagnostic with an empty history in each interval. It cannot issue a command.
"""
import csv,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_recovery import budget_replay as old
from s2r_recovery.budget_replay import digest,require,save,tick
from s2r_async.recorded import Original
from .clock_limit import MS,TTL,STEP,limits,ceiling,faults_in

N=24
BASE=old.VISION/'横穿复核01/budget/相位.csv'
INPUTS={**old.HASH,BASE:'20f08429a50f91140c455abc23b27753cbd7ff6e2fd2cd4a1f62d59c886ed8e0'}

def native(session):
    rows,frames,faults,terminal=old.load(session)
    rec,_=old.project(rows,frames,terminal,None)
    with BASE.open(encoding='utf-8-sig') as f:
        prev=[r for r in csv.DictReader(f) if r['profile']=='native' and r['session']==session]
    out=[]
    for offset in range(20):
        p=old.phase(rec,faults,rec[0]['ready_ns']+offset*MS,offset)
        row=dict(session=session,profile='native',**p)
        require({k:str(v) for k,v in row.items()}==prev[offset],'native replay differs')
        out.append(row)
    return out

def sample(r,f):
    seq=r.get('source_seq',r['seq'])
    s=r['stamp_ns']
    expiry=s+TTL-r['conversion_ns']
    dq=max(v['stamp_ns']+v['dequeue_ns'] for v in f)
    rx=max(v['host_ns']for v in f)
    link=max(v['host_ns']for q in f for v in q['refs'].values())
    require(all(max(v['host_ns']for v in q['refs'].values())<=q['host_ns'] for q in f),'link future')
    require(s<=dq<=rx==r['received_ns']<r['ready_ns'],'time order')
    invalid=set(old.issues(rx-s,r['conversion_ns'],0,r['skew_ns']+sum(q['uncertainty_ns']for q in f)))
    invalid.update(e for q in f for e in q['invalid'])
    invalid.update(v for v in r['invalid'] if v not in ('age','gap'))
    return dict(seq=seq,stamp_ns=s,guard_ns=r['conversion_ns'],expiry_ns=expiry,rx_ns=rx,
                dq_ns=max(dq,link),both_dequeued_ns=dq,latest_link_ns=link,
                service_ns=r['ready_ns']-rx,imu_age_max_ns=max(v['refs']['imu']['age_ns']for v in f),
                imu_host_gap_ns=max(v['refs']['imu']['previous_host_gap_ns'] or 0 for v in f),
                tip=int(bool(r['early'])),alarm=int(r['alarm'] or r['people_risk']),
                broken=int(not r['strict_links']),invalid='|'.join(sorted(invalid)))

def reject(series,events):
    return dict(alert=sum(r['alarm'] or r['tip'] for r in series),links=sum(r['broken'] for r in series),
                source=sum(bool(r['invalid']) for r in series),
                faults=faults_in(events,series[0]['stamp_ns'],series[-1]['expiry_ns']))

def trial(rows,start,cost,phase):
    """One offline check using the unchanged callback gate and explicit deliveries."""
    if cost<0 or type(cost)!=int or len(rows)!=N:raise ValueError('duration')
    trace=[]
    for r,s in zip(rows,start,strict=True):
        # Every probe is shorter than the sampling interval. Service itself
        # is modelled, never a measurement. The recorded pair is indivisible.
        ready=s+cost
        if (r['alarm'] or r['people_risk'] or r['early'] or not r['strict_links'] or
            s<r['stamp_ns'] or (trace and not trace[-1]['ready_ns']<=s)):
            raise ValueError('non-clear input or backlog')
        trace.append(dict(r,ready_ns=ready,received_ns=s,age_ns=ready-r['stamp_ns'],
             gap_ns=ready-trace[-1]['ready_ns'] if trace else 0,
             invalid=[v for v in r['invalid'] if v not in ('age','gap')]))
    gate=Original(trace,'early',[])
    first=tick(trace[0]['ready_ns'],phase)
    third=tick(trace[2]['ready_ns'],phase)
    last=tick(trace[-1]['ready_ns'],phase)
    require(last-third>=2_000*MS,'short observation')
    count=0
    for t in range(first,last+1,STEP):
        result=gate.tick(t)
        if result['invalid']:return False
        require(result['admit']==(t>=third),'premature or missed streak')
        count+=len(result['full'])
    require(count==len(trace),'missing deliveries')
    return True

def verify(job):
    rows,start,d,stats=job
    tests=0
    for key in ('worst','best'):
        at=stats[key+'_phase_ns']
        n=stats[key+'_ns']
        require(n==ceiling(start,d,at),'phase witness')
        if n>=0:
            require(trial(rows,start,n,at),'unexpected denial')
            tests+=1
        require(not trial(rows,start,max(0,n+1),at),'unexpected continuation')
        tests+=1
    return tests

def data(s):
    rows,frames,faults,_=old.load(s)
    events=sorted(p[0] for p in faults)
    items=[dict(session=s,**sample(r,frames[2*i:2*i+2])) for i,r in enumerate(rows)]
    windows=[];jobs=[];detail=[]
    for i in range(len(items)-N+1):
        z=items[i:i+N]
        seq=z[0]['seq']
        require([x['seq']for x in z]==list(range(seq,seq+N)),'gap')
        exclude=reject(z,events)
        main=int(s=='D' and seq>=4473 and z[-1]['seq']<=5048)
        key=dict(session=s,start_seq=seq,last_seq=z[-1]['seq'],main=main)
        windows.append(dict(**key,**exclude,eligible=int(not any(exclude.values()))))
        if any(exclude.values()):continue
        for variant in ('rx','dq'):
            start=[r[variant+'_ns'] for r in z]
            deadlines=[r['expiry_ns'] for r in z]
            # Independent of cost or phase, at least 2 seconds of callbacks
            # follow the first admissible third complete pair.
            require(start[-1]-start[2]>=2000*MS,'cannot guarantee two seconds')
            obs=[r['service_ns'] for r in z]
            require(all(0<g<=250*MS for g in (b-a for a,b in zip(start,start[1:]))),'service cadence')
            stats=limits(start,deadlines)
            require(stats['best_ns']<min(b-a for a,b in zip(start,start[1:])),'overlap')
            jobs.append((rows[i:i+N],start,deadlines,stats))
            phase=[ceiling(start,deadlines,rows[0]['ready_ns']+j*MS) for j in range(20)]
            require(stats['worst_ns']<=min(phase)<=max(phase)<=stats['best_ns'],'grid')
            # Difference from the previous image expiry if the original
            # measured RX-to-completion residence occurs after this join.
            diff=[d-(t+cost) for d,t,cost in zip(deadlines[:-1],start[1:],obs[1:],strict=True)]
            detail.append(dict(**key,source=variant,**stats,limit_seq=seq+stats['limiter'],
                selected_min_ns=min(phase),selected_max_ns=max(phase),reference_ns=rows[0]['ready_ns'],
                cost_min_ns=min(obs),cost_max_ns=max(obs),residual_min_ns=min(diff),
                missed_intervals=sum(v<0 for v in diff),
                phase_ns='|'.join(map(str,phase))))
    return items,windows,jobs,detail

def main(dest):
    for p,sha in INPUTS.items():require(digest(p)==sha,'changed input')
    dest.mkdir()
    clocks=[];screens=[];jobs=[];detail=[]
    with ProcessPoolExecutor(3) as pool:
        pending=[pool.submit(native,s)for s in 'CD']
        for s in 'CD':
            items,windows,trial_jobs,cases=data(s)
            clocks+=items;screens+=windows;jobs+=trial_jobs;detail+=cases
            print(s,len(items),len(windows),len(cases),flush=True)
        save(dest/'源时刻.csv',clocks)
        save(dest/'筛选.csv',screens)
        tests=list(pool.map(verify,jobs,chunksize=8))
        print('gate tests',sum(tests),flush=True)
        for row,n in zip(detail,tests,strict=True):row['gate_checks']=n
        save(dest/'容限.csv',detail)
        runs=[r for f in pending for r in f.result()]
        save(dest/'整场.csv',runs)
    print('native',len(runs),sum(r['permits_early']for r in runs),flush=True)
    with (dest/'来源.json').open('x') as f:
        json.dump(dict(inputs={str(p):sha for p,sha in INPUTS.items()},
            scripts={p.name:digest(p)for p in sorted(Path(__file__).parent.glob('clock_*.py'))},
            n=N,step_ns=STEP,ttl_ns=TTL,offline=True,probe_checks=sum(tests)),
            f,ensure_ascii=False,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
