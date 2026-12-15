"""Clock-safe wheel interventions. Bit 0 wheel, 1 leg, 2 physics."""
import numpy as np
STEP=500_000
MS=1_000_000
SPECS=tuple(a+b for a in ('','delay','motor','fit') for b in ('SS','RS','SR','RR'))+('delayClosed','motorClosed','fitClosed')
def held(t,x,q):
    if (min(q)<t[0] or len(t)!=len(x) or np.any(np.diff(t)<=0)
        or not np.isfinite(x).all()): raise ValueError('sequence')
    return x[t.searchsorted(q,'right')-1]

def gains(e):
    from math import comb
    if len(e) not in (8,16):raise ValueError('incomplete cube')
    n=len(e).bit_length()-1
    return np.stack([sum((e[i]-e[i|bit])/(n*comb(n-1,i.bit_count()))
                       for i in range(len(e)) if not i&bit) for bit in [1<<k for k in range(n)]])

def mix(a,b,bits):
    if a.shape!=b.shape or a.shape[1:]!=(16,6) or not 0<=bits<8:
        raise ValueError('mix')
    z=a.copy()
    if bits&1:z[:,12:]=b[:,12:]
    if bits&2:z[:,:12]=b[:,:12]
    return z
