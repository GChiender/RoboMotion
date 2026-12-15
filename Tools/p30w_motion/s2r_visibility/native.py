"""Replay recorded clocks without changing timestamps. Test an added fixed processing charge."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,heapq
import numpy as np
from .window import spans,longest,STEP,TTL
from s2r_recovery import budget_replay as prior
from s2r_async.recorded import Original
from s2r_rgb.inputs import require,sha
from s2r_mission.branch import csv_out

def scenario(job):
    session,mode,image=job
    with image.open(encoding='utf-8-sig') as stream:
        evidence=[x for x in csv.DictReader(stream) if x['session']==session]
    src,_,faults,terminal=prior.load(session)
    added=6_000_000 if mode=='mask' else 0
    rows=[];hidden=[];previous=None
    for i,item in enumerate(src):
        r=dict(item);delay=item['ready_ns']+added
        exposure=evidence[2*i:2*i+2]
        r['ready_ns']=delay
        r['age_ns']+=added
        flags=list(item['invalid'])
        if r['age_ns']+r['conversion_ns']>TTL:flags.append('age')
        if delay>=terminal:flags.append('telemetry_ended')
        r['invalid']=sorted(set(flags))
        require(previous is None or previous<delay,'order')
        previous=delay
        unknown=[]
        for x,z in zip(exposure,r['views'],strict=True):
            require(x['sha']==z['sha256'] and x['cam']==z['camera'] and int(x['seq'])==r.get('source_seq',i),'evidence')
            unknown.append(added>0 and x['edge']=='1')
        rows.append(r);hidden.append(unknown)
    ready=np.array([r['ready_ns'] for r in rows],dtype='i8')
    deadlines=np.array([r['stamp_ns']+TTL-r['conversion_ns'] for r in rows],dtype='i8')
    counts=[]
    for k in range(20):
        gate=Original(rows,'early',faults)
        # The extra image state is delivered only alongside its own full result.
        q=gate.c.queue
        for j,(t,packet) in enumerate(q):
            sid=packet[0]
            obs=tuple(2 if not v and u else v for u,v in zip(hidden[sid],packet[4],strict=True))
            q[j]=(t,(*packet[:4],obs,packet[5]))
        heapq.heapify(q)
        origin=src[0]['ready_ns']+k*1_000_000
        start=prior.tick(rows[0]['ready_ns'],origin)
        last=max(ready[-1],max(t for t,_ in faults))
        approved=unknowns=deliveries=0
        trip=None
        for t in range(start,last+STEP,STEP):
            tick=gate.tick(t)
            if tick['invalid'] and trip is None:trip=(tick['issues'][0],t)
            approved+=int(tick['admit'])
            unknowns+=sum(any(hidden[i]) for i in tick['full'])
            deliveries+=len(tick['full'])
        eligible=spans(ready,deadlines,origin)
        require(len(rows)==deliveries and sum(map(any,hidden))==unknowns,'incomplete')
        counts.append(dict(session=session,arm=mode,phase_ms=k,pairs=deliveries,hidden=unknowns,
                steady_intervals=int(eligible.sum()),max_chain=longest(eligible),permits=approved,
                first_fault=trip[0] if trip else None,first_ms=(trip[1]-start)/1e6 if trip else None,
                worst_slack_ms=float(np.min(deadlines[:-1]-ready[1:]))/1e6))
    print(session,mode,len(counts),sum(r['permits'] for r in counts),max(r['max_chain'] for r in counts))
    return counts

def run(src,out):
    for p,digest in prior.HASH.items():require(sha(p)==digest,'clock source')
    with ProcessPoolExecutor(4) as pool:
        rows=[r for group in pool.map(scenario,[(s,v,src/'原图逐帧.csv') for s in 'CD' for v in ('base','mask')]) for r in group]
    out.mkdir()
    csv_out(out/'整段门控.csv',rows)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
