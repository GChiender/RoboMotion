"""Reject any partial, mismatched or tail-regressing paired result."""
from math import isfinite

def decision(runs):
    return len(runs)==2 and all(
        all(isfinite(d[k]) for k in ('gain_ms','tail_ms','alarm_ms')) and
        d['gain_ms']>=3 and d['tail_ms']<=0 and d['alarm_ms']<=0 and
        d['differences']==0 for d in runs)
