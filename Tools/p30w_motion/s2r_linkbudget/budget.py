"""Causal deadlines for complete front/rear pairs. All times are integer ns."""
MS=1_000_000
CALL=20*MS
TTL=250*MS
WARM=-104_002_188

def _ints(*fields):
    if not all(type(x) is int for x in fields):raise ValueError('integer ns required')
def delivered(ready):
    _ints(ready)
    return -((-ready)//CALL)*CALL
def expiry(stamp):
    _ints(stamp)
    # First tick at which keeping this sample until the following tick is invalid.
    return (stamp+TTL)//CALL*CALL
def capacity(prev,anchor,margin):
    _ints(prev,anchor,margin)
    if anchor<=prev or margin<0:raise ValueError('invalid timeline')
    return TTL-CALL-(anchor-prev)-margin
def stages(dq,transfer,work,last):
    _ints(dq,transfer,work,last)
    if transfer<0 or work<=0:raise ValueError('invalid service')
    arrival=dq+transfer
    start=max(arrival,last)
    return arrival,start,start+work
