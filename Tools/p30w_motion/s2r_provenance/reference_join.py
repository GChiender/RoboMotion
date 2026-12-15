"""As-of association with separate source, exposure and receipt clocks."""
from bisect import bisect_right
from .reference import ERROR

def join(receipt,frame,error,packets):
    """Ordered on receipt. Only measurements with an interval entirely before exposure."""
    i=bisect_right(packets,receipt,key=lambda r:r['rx'])
    for j in range(i-1,-1,-1):
        p=packets[j]
        if p['t']+p['error']<=frame-error:
            delta=frame+error-p['t']+p['error']
            return p['seq'],None if delta<=ERROR else 'alignment'
    return None,'no_causal_sample' if i else 'missing'

def gap_bound(rows,ppm):
    """Lower bound on largest latency using two stamped receipts without a shared time origin."""
    if type(ppm)!=int or ppm<0:raise ValueError('ppm')
    best=(0,None,None)
    for sign in [-1,1]:
        least=None
        for i,(t,rx,error) in enumerate(rows):
            value=(rx-t)*sign*1_000_000-ppm*t
            if least is not None:
                lower=(value-error*1_000_000-least)//1_000_000
                if lower>best[0]:best=(lower,k,i)
            v=value+error*1_000_000
            if least is None or v<least:least,k=v,i
    return best
