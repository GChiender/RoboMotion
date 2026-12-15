"""Recover original C1 and D timestamps. No image decoding, inference, camera or remote I/O."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import json
import numpy as np
from s2r_recovery.budget_replay import load, read, HASH, D, ROOT
from s2r_async.recorded import Original
from s2r_frameguard.pipe_clock import pairs
from s2r_newaisle.texture_run import digest, write, require
from .pipe import jobs_from, completed, latest, MS, STEP, TTL
from .pipe_phase import candidate,phase
from .pipe_imu import audit
from concurrent.futures import ProcessPoolExecutor


def gate(rows,faults):
    start=rows[0]['ready_ns']
    end=max(rows[-1]['ready_ns'],max(t for t,_ in faults))
    original=Original(rows,'early',faults)
    counts=Counter()
    first=None
    delivered=[]
    for at in range(start,end+STEP,STEP):
        outcome=original.tick(at)
        if first is None and outcome['invalid']:
            first=(at-start,outcome['issues'][0])
        counts.update(ticks=1,latched_ticks=int(outcome['invalid']),permits=int(outcome['admit']),
                      hints=len(outcome['alerts']),errors=len(outcome['telemetry']))
        delivered.extend(outcome['full'])
        require(not outcome['admit'],'historical permit differs')
    require(delivered==[r['seq'] for r in rows] and counts['hints']==sum(len(r['early']) for r in rows)
        and counts['errors']==len(faults)+sum(len(r['invalid']) for r in rows),'gate coverage')
    return dict(counts,pairs=len(rows),alarms=sum(bool(r['alarm']) for r in rows),
                first_fault_ns=first[0],reason=first[1])


def losses(s,rows,start):
    """Counterfactual impact of deleting records, never feed deleted data to the gate."""
    out=[]
    for scope,part,at in [('self',rows,'ready_ns'),('self_regular',rows[start:],'ready_ns'),
                          ('next_arrival',rows[start+1:],'received_ns'),
                          ('next_full',rows[start+1:],'ready_ns')]:
        prior=part if scope.startswith('self') else rows[start:-1]
        reject=[r for p,r in zip(prior,part,strict=True)
                if r[at]-p['stamp_ns']+p['conversion_ns']>TTL]
        out.append(dict(session=s,policy=scope,considered=len(part),discarded=len(reject),
                 alarm=sum(bool(r['alarm']) for r in reject),
                 people=sum(bool(r['people_risk']) for r in reject),
                 alarm_without_hint=sum(bool(r['alarm'] and not r['early']) for r in reject),
                 people_without_hint=sum(bool(r['people_risk'] and not any(e[1] for e in r['early'])) for r in reject),
                 first_seq=reject[0].get('source_seq',reject[0]['seq']) if reject else None))
    return out


def measured(s,rows,frames,gpu,n):
    name,raw,_=next(pairs(s))
    ids=np.array([g['seq'] for g in gpu])
    selected=raw[np.searchsorted(raw[:,0,0],ids)]
    require(name==s+'1' and np.array_equal(ids,selected[:,0,0]) and np.all(np.diff(ids)==1),'paired indices')
    # Native raw camera order is front/rear. Archived replay stores rear/front.
    require([g['due'] for g in gpu]==selected[:,::-1,3].tolist()
        and [f['v4l2_ns'] for f in frames]==selected[:,::-1,1].reshape(-1).tolist(),'camera clock')
    require(completed([g['due'] for g in gpu],jobs_from(gpu))==[g['done'] for g in gpu],'native queue')
    data=selected[n:,::-1,:]
    ids=ids[n:]
    stamp=data[:,:,1].min(1)
    late=data[:,:,1].max(1)
    q=data[:,:,2].max(1)
    margin=data[:,:,7].max(1)
    require(np.all(q>=late) and np.all(np.diff(q)>0) and np.all(np.diff(stamp)>0)
        and np.all(late-stamp+data[:,:,7].sum(1)<=10*MS)
        and [r['conversion_ns'] for r in rows[n:]]==margin.tolist(),'paired margins')
    deadline=stamp[:-1]+TTL-margin[:-1]
    work=np.array([g['done']-g['infer'] for g in gpu[n+1:]])
    # Even the minimal post-dequeue time excludes transfer, pre-inference and callback.
    deficit=q[1:]+work*100//101-deadline
    skip=q[2:]-deadline[:-1]
    require(np.all(deficit>0) and np.all(skip>0),'inspect possible on-time pairs')
    cert=[]
    for j,r in enumerate(rows[n+1:]):
        prior=rows[n+j]
        cert.append(dict(session=s,seq=int(ids[j+1]),prior_stamp_ns=stamp[j],guard_ns=margin[j],
            dequeue_ns=q[j+1],host_infer_to_done_ns=work[j],optimistic_late_ns=deficit[j],
            skip_dequeue_ns=q[j+2] if j<len(skip) else None,
            skip_late_ns=skip[j] if j<len(skip) else None,
            arrival_late_ns=r['received_ns']-prior['stamp_ns']+prior['conversion_ns']-TTL,
            complete_late_ns=r['ready_ns']-prior['stamp_ns']+prior['conversion_ns']-TTL,
            self_late_ns=r['age_ns']+r['conversion_ns']-TTL,
            alarm=int(r['alarm']),people=int(r['people_risk']),hint=int(bool(r['early'])),
            people_hint=int(any(e[1] for e in r['early']))))
    # First frame is checked against itself. Every later pair must also replace its predecessor.
    limits=np.r_[deadline[0],deadline]-STEP
    worst=int(np.argmin(deficit))
    result=dict(links=len(deficit),lost=int((deficit>0).sum()),min_short_ns=int(deficit.min()),
                closest_seq=int(ids[worst+1]),skips=len(skip),min_skip_ns=int(skip.min()),
                skip_seq=int(ids[1+np.argmin(skip)]),median_dq_from_latest_ns=int(np.median(q-late)))
    return result,cert,(ids,limits,late,q)


def sweep(s,n,gpu,inputs):
    ids,limits,late,q=inputs
    budget=[]
    for rate in (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16):
        jobs=jobs_from(gpu,rate)[n:]
        cap=np.array(latest(limits.tolist(),jobs)).min(1)
        independent=np.array([int(d)-g-max(a+c,b+e)
            for d,((a,b),(c,e),g) in zip(limits,jobs,strict=True)])
        require(np.all(independent>=cap),'dependency')
        row=dict(session=s,rate=rate,pairs=len(ids),queue_tighter=int((cap<independent).sum()),
                 independent_after_later_ns=int((independent-late).min()))
        for tag,base in [('dequeue',q),('later',late)]:
            room=cap-base
            k=int(np.argmin(room))
            top=int(room[k])
            # Verify the algebraic limit even when infeasible, without representing a
            # negative budget as a feasible camera. Positive time origin is arbitrary.
            first_bad=None
            for extra in (0,1):
                rx=[(r,r) for r in (base+top+extra).tolist()]
                done=np.array(completed(rx,jobs))
                bad=np.flatnonzero(done>limits)
                require(bool(len(bad))==bool(extra),'1 ns reversal')
                if len(bad):first_bad=int(ids[bad[0]])
            row.update({tag+'_ns':top,tag+'_constraining_seq':int(ids[k]),tag+'_failure_seq':first_bad})
        budget.append(row)
    return budget


def run(s):
    rows,frames,faults,terminal=load(s)
    gpu=read((D if s=='D' else ROOT/'replay')/'gpu.jsonl')
    n=7 if s=='D' else 0
    proof,cert,inputs=measured(s,rows,frames,gpu,n)
    alt=candidate(rows,gpu,frames,n,terminal)
    proof["pre_fault"]=sum(r["ready_ns"]<faults[0][0] for r in alt)
    proof["pre_fault_alerts"]=sum(r["alarm"] and r["ready_ns"]<faults[0][0] for r in alt)
    proof["alt_min_ns"]=min(a["stamp_ns"]+TTL-STEP-a["conversion_ns"]-b["ready_ns"] for a,b in zip(alt,alt[1:]))
    require(proof["alt_min_ns"]>=0 and faults[0][0]==min(t for t,_ in faults),"shadow clock")
    return (dict(proof,gate=gate(rows,faults),start=gpu[n]['seq'],end=gpu[-1]['seq']),
            cert,sweep(s,n,gpu,inputs),losses(s,rows,n),phase(s,alt,faults),audit(s,faults))


def execute(dest):
    from .pipe_report import describe
    require((STEP,TTL)==(20*MS,250*MS),'gate version')
    require(all(digest(path)==pin for path,pin in HASH.items()),'inputs')
    with ProcessPoolExecutor(2) as pool:
        d,c=pool.map(run,'DC')
    data={'逐次交接':d[1]+c[1],'分段预算':d[2]+c[2],'丢帧损失':d[3]+c[3],'假设回放':d[4]+c[4],'收包原件':d[5]+c[5]}
    result=dict(D=d[0],C=c[0],counts={k:len(v) for k,v in data.items()},
                archive_hashes=sorted(HASH.values()),delay_limit_ms=250,tick_ms=20,
                offline_only=True,independent=False,physical_rollouts=0)
    require(result['counts']=={'逐次交接':11692,'分段预算':32,'丢帧损失':8,'假设回放':40,'收包原件':179},'counts')
    report=describe(result,data)
    dest.mkdir(exist_ok=False)
    for name,items in data.items():
        write(dest/(name+'.csv'),items)
    (dest/'汇总.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (dest/'报告.md').write_text(report)
    print('PASS',result['counts'])


def main():
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    if not args.verify:
        execute(args.dest)
        return
    with TemporaryDirectory(dir=args.dest.parent) as d:
        check=Path(d)/'expected'
        execute(check)
        for name in check.iterdir():
            require(digest(args.dest/name.name)==digest(name),name.name)


if __name__=='__main__':main()
