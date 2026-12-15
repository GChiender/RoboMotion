"""Independent expiry timing and final motion checks."""
import numpy as np
from s2r_async.lease import STEP,TTL,MS
def expiry_ms(stamp_ns,margin_ns):
    if (TTL,STEP)!=(250*MS,20*MS):raise ValueError('changed guard')
    return ((stamp_ns-margin_ns+TTL-STEP)//STEP+1)*20
def rest(mask,end):
    observed=np.flatnonzero(mask[:end])
    if not len(observed):return 0
    return int(observed[-1]+1)*20 if observed[-1]+1<end else None
