"""Monotonic-clock tests on archived source and arrival events."""
import numpy as np

PPM=1_000_000
MS=1_000_000

def difference(qf,qr,hf,hr,ppm=10000):
    """Outward-rounded limits on rear delay minus front delay, in board ns."""
    if not 0<=ppm<PPM:raise ValueError('relative rate')
    d=(hr-hf)*PPM
    step=qr-qf
    a,b=(PPM+ppm,PPM-ppm) if d>=0 else (PPM-ppm,PPM+ppm)
    return d//a-step,-((-d)//b)-step

def bound(q,h,Q,H,ppm=10000):
    """Conditional latency floor and UDP witness. q,h are validated increasing ns."""
    if not 0<=ppm<PPM:raise ValueError('relative rate')
    if not len(q) or Q<q[0] or Q>q[-1]:return None,None
    i=q.searchsorted(Q-2000*MS)
    j=h.searchsorted(H,'right')
    if j<=i:return None,None
    dx=H-h[i:j]
    if dx[0]>np.iinfo('i8').max//PPM:raise ValueError('host clock jump')
    values=(dx*PPM//(PPM+ppm))+(q[i:j]-Q)
    k=values.argmax()
    return (int(values[k]),int(i+k)) if values[k]>0 else (0,None)

def projection(f,r):
    """One common shift retains measured arrival order and archived oldest-frame age."""
    origin=min(f['s'],r['s'])-min(f['v'],r['v'])
    return tuple(v['h']-origin-v['q'] for v in (f,r))

def shift(t,h,v,r):
    """Equal-rate 2 s lower envelope of host-minus-board, using only available packets."""
    i=t.searchsorted(v-2000*MS)
    j=min(t.searchsorted(v,'right'),h.searchsorted(r,'right'))
    return int(np.min(h[i:j]-t[i:j])) if i<j else None

def pause(t,a,b):
    """Longest interval with no deliveries, clipped at both endpoints of observation."""
    if a>b:raise ValueError('ordering')
    if not len(t) or a<t[0] or b>t[-1]:return None,None,None
    vals=t[t.searchsorted(a,'right'):t.searchsorted(b)]
    edges=np.r_[a,vals,b]
    k=np.argmax(np.diff(edges))
    return len(vals),int(edges[k]),int(edges[k+1])
