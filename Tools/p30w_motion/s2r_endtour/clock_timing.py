"""Integer-nanosecond delivery clock independent of the simulator's timeline."""
from .clock_core import MS,STEP,FRESH,require

WARM_FRONT=-104_002_188
CLOCK_KEYS='seq front_ns rear_ns dq_ns margin_ns rx_ns'.split()

def elapsed(previous,ready,last_commit):
    # Delivery cannot precede the result, or the next slot after the previous publication.
    commit=max(ready,last_commit+STEP)
    limit=previous+FRESH
    use=commit+(-commit)%STEP
    deadline=limit-limit%STEP
    # For phase p the final usable tick is the last p (mod 20 ms) at or before limit.
    mask=sum(1<<p for p in range(20) if commit>limit-(limit-p*MS)%STEP)
    require((mask&1)==int(use>limit),'phase 0')
    return dict(ready_ns=ready,commit_ns=commit,previous_ns=previous,use_ns=use,deadline_ns=deadline,
                slack_ns=deadline-commit,late=mask&1,phases_late=mask.bit_count(),phase_mask=mask,
                publish_wait_ns=commit-ready,tick_wait_ns=use-commit,age_ns=use-previous,prev_commit_ns=last_commit)

def timeline(frames,durations):
    require(len(frames)==len(durations)>0,'timing coverage')
    result=[]
    prev=WARM_FRONT
    last=-STEP
    for i,(f,d) in enumerate(zip(frames,durations,strict=True)):
        item={k:f[k] for k in CLOCK_KEYS}
        seq,front,rear,dq,margin,rx=item.values()
        require(all(type(x) is int for x in [*item.values(),d]) and seq==7+i and
                prev<front-margin and front<rear<dq<rx and d>0 and margin>=0,'clock input')
        item.update(latency_ns=d,**elapsed(prev,rx+d,last))
        result.append(item)
        prev=front-margin
        last=item['commit_ns']
    return result

def budget(t):
    gap=t['front_ns']-t['previous_ns']
    sides=t['rear_ns']-t['front_ns']
    dequeue=t['dq_ns']-t['rear_ns']
    transfer=t['rx_ns']-t['dq_ns']
    received=gap+sides+dequeue+transfer+t['adjustment']
    ready=received+t['after_join']+t['publish_wait_ns']
    phase=FRESH+t['previous_ns']-t['deadline_ns']
    require(0<=phase<STEP and ready+phase+t['slack_ns']==FRESH and
            ready+t['tick_wait_ns']==t['age_ns'] and t['after_join']+t['adjustment']==t['latency_ns'],
            'freshness reconciliation')
    return dict(source_gap_ns=gap,sides_ns=sides,dequeue_ns=dequeue,transfer_ns=transfer,
                source_age_ns=received,phase_loss_ns=phase)
