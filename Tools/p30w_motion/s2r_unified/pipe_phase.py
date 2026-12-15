"""Sensitivity only. No synthetic admission can override a real veto."""
from s2r_newaisle.texture_run import require
from s2r_jointloop.camera_release import issues
from s2r_async.recorded import Original
from .pipe import project, STEP, MS


def candidate(rows,gpu,frames,n,terminal):
    # An assumed 55 ms on each pair after the later estimated view timestamp.
    # Jobs shifted as a whole. Existing source faults and original view refs are immutable.
    part=rows[n:]
    due=[]
    for i,r in enumerate(rows[n:],n):
        pair=frames[2*i:2*i+2]
        rx=max(v['stamp_ns'] for v in pair)+55*MS
        latest=max(y['host_ns'] for v in pair for y in v['refs'].values())
        require(latest<=rx,'future telemetry')
        due.append((rx,rx))
    hints=[[at for at,_,_ in r['early']] for r in part]
    clocks=project(gpu[n:],due,hints,2)
    out=[]
    prev=None
    for k,(r,rx,(_,early,done)) in enumerate(zip(part,due,clocks,strict=True)):
        pair=frames[2*(n+k):2*(n+k)+2]
        gap=done-prev if prev is not None else 0
        age=done-r['stamp_ns']
        m=r['conversion_ns']
        bad=issues(age,m,gap,r['skew_ns']+sum(v['uncertainty_ns'] for v in pair))
        for v in pair:bad.extend(v['invalid'])
        if done>=terminal:bad.append('telemetry_ended')
        hints=[[at,person,key] for at,(_,person,key) in zip(early,r['early'],strict=True)]
        out.append(dict(r,received_ns=rx[0],ready_ns=done,age_ns=age,gap_ns=gap,
                        early=hints,invalid=sorted(set(bad))))
        prev=done
    return out


def phase(name,rows,faults):
    start=rows[0]['ready_ns']
    end=max(rows[-1]['ready_ns'],max(t for t,_ in faults))
    hints=sum(len(r['early']) for r in rows)
    nerrors=len(faults)+sum(len(r['invalid']) for r in rows)
    result=[]
    for offset in range(20):
        gate=Original(rows,'early',faults)
        seen=alarms=errors=permits=at_fault=0
        first=None
        for t in range(start+offset*MS,end+STEP,STEP):
            v=gate.tick(t)
            seen+=len(v['full'])
            alarms+=len(v['alerts'])
            errors+=len(v['telemetry'])
            permits+=v['admit']
            if first is None and v['invalid']:
                first=v['issues'][0]
                at_fault=t-start
            require(first is None or not v['admit'],'unexpected resume')
        require((seen,alarms,errors)==(len(rows),hints,nerrors),'missing signals')
        result.append(dict(session=name,phase_ms=offset,pairs=seen,hints=alarms,errors=errors,
                           full_alarms=sum(r['alarm'] for r in rows),first_issue=first,
                           after_first_ms=at_fault/MS,permit_ticks=permits))
    return result
