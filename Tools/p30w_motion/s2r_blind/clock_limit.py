"""Offline timing envelope. Costs are constant non-negative integers in ns.

Input pairs are a contiguous, already screened interval. The join time is when
both images and all source links are available. No API authorizes motion.
"""
from bisect import bisect_left,bisect_right
from s2r_async.lease import MS,STEP,TTL

def edges(start,deadline):
    if len(start)!=len(deadline) or not start:
        raise ValueError("pairs")
    for times in start,deadline:
        if any(type(t)!=int or t<0 for t in times) or any(b<=a for a,b in zip(times,times[1:])):
            raise ValueError("times must increase")
    # At the first callback for each delivery the prior pair can expire that
    # instant. The new pair must be usable through the following callback.
    return [min(deadline[i-1],t-STEP) if i else t-STEP for i,t in enumerate(deadline)]

def _cap(start,ends,phase):
    return min(d-(d-phase)%STEP-t for d,t in zip(ends,start,strict=True))

def ceiling(start,deadline,phase):
    if type(phase)!=int:raise ValueError("callback")
    return _cap(start,edges(start,deadline),phase)

def limits(start,deadline):
    ends=edges(start,deadline)
    raw,j=min((d-t,i) for i,(d,t) in enumerate(zip(ends,start,strict=True)))
    # A callback 1 ns later in phase than the limiting endpoint is the
    # worst case. The minimum of all slacks rises 1 ns per ns between jumps.
    # Its maximum lies just before a jump, i.e. at an endpoint's phase.
    best,phase=max((_cap(start,ends,d%STEP),d%STEP) for d in ends)
    return dict(raw_ns=raw,worst_ns=raw-STEP+1,worst_phase_ns=(ends[j]+1)%STEP,
                limiter=j,best_ns=best,best_phase_ns=phase)

def faults_in(times,lo,hi):
    if lo>hi:raise ValueError("order")
    return bisect_right(times,hi)-bisect_left(times,lo)
