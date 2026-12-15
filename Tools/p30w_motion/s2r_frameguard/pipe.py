"""Offline dual-camera veto side channel and critical-path model."""
from s2r_async.lease import TTL, STEP, MS


def earlier(old, done, sides, delay=0):
    """Earliest advisory marker. A negative side is never a release."""
    if (len(sides)!=2 or delay<0 or (old is not None and not 0<=old<=done)
            or any(not 0<=at<=done or type(flag)!=bool for at,flag in sides)):
        raise ValueError('side clock or flags')
    arrivals=[at+delay for at,flag in sides if flag and at+delay<done]
    return min(arrivals+([old] if old is not None else []),default=None)


def slack(prior, margin, current, seq_delta):
    """Conservative sub-cycle service budget. No extrapolation across missing IDs."""
    if current<prior or margin<0 or seq_delta<=0:raise ValueError('ordering')
    return prior + TTL - STEP - margin - current if seq_delta==1 else None


def split(free, last, arrivals, decode, work):
    """Independent per-camera decode workers, one non-preemptive dual inference."""
    if min(*free,last,*arrivals,*decode,work)<0 or any(len(v)!=2 for v in (free,arrivals,decode)):
        raise ValueError('work or slots')
    ends=[max(busy,rx)+dt for busy,rx,dt in zip(free,arrivals,decode)]
    return ends,max(last,*ends)+work


def lane_limits(oldest, margin, current, serial_gap, joint):
    """Budget per lane with a shared post-join stage. Negative values are hard misses."""
    if len(current)!=2 or joint<0:raise ValueError('join')
    pair=[slack(oldest,margin,t,serial_gap) for t in current]
    return None if None in pair else [v-joint for v in pair]
