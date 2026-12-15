"""Pair sampled motion thresholds. Never infer transport or isolated mechanical delay."""
import numpy as np

def pair(a,b):
    if a['status']!='estimated' or b['status']!='estimated':return None
    if (a['channel']!=b['channel'] or
            a['command_effort_change_nm_at_baseline']*b['command_effort_change_nm_at_baseline']<=0):
        return None
    l,h=a['interval_ms']
    k,m=b['interval_ms']
    if not np.isfinite([l,h,k,m]).all() or not (0<=l<=h and 0<=k<=m):raise ValueError('bracket')
    return h-m,l-m,h-k,(l-m>=-4. and h-k<=4.)


def intervention(t,y,onset,j):
    if (j is not None and not 0<=j<16) or np.any(np.diff(t)<=0) or y.shape!=(len(t),16,6):
        raise ValueError('axis or time order')
    i=t.searchsorted(onset)
    if not 0<i<len(t) or t[i]!=onset:raise ValueError('prehistory')
    q=y.copy()
    if j is None:q[i:]=q[i-1]
    else:q[i:,j]=q[i-1,j]
    return q
