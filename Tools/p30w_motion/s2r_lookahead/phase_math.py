"""Estimate the encoder offset using only strictly earlier board packets."""
import numpy as np

MS=1_000_000
CAP=12.49
WIDTH=12.5
BRANCHES=('sr9','edge','history','far','sr9B','gateB','historyB')


def origin(t,q,v,start):
    i=t.searchsorted(start-30000*MS)
    j=t.searchsorted(start)
    if j<=i or not 0<start-t[j-1]<=4*MS:raise ValueError('stale wheel data')
    t,q,v=t[i:j],q[i:j],v[i:j]
    if not (np.isfinite(q).all() and np.isfinite(v).all() and np.all(np.diff(t)>0)):
        raise ValueError('invalid clock or position')
    gaps=np.flatnonzero(np.diff(t)>4*MS)
    a=gaps[-1]+1 if len(gaps) else 0
    z=np.flatnonzero(abs(q[a:])<CAP)
    last=float(q[-1])
    if len(z):
        b=a+z[-1]
        integrated=float((np.diff(t[b:])*1e-9)@((v[b:-1]+v[b+1:])*.5))
        hist=float(q[b]+integrated)
        anchor=int(t[b])
        known=float(q[b])
        far=hist
    else:
        hist=last
        anchor=known=integrated=None
        far=last+np.copysign(WIDTH,last)
    return dict(last_ns=int(t[-1]),first_ns=int(t[a]),anchor_ns=anchor,anchor_q=known,
                integrated=integrated,edge=last,history=hist,far=float(far),
                valid_samples=len(t)-int(a),max_gap_ms=float(np.diff(t[a:]).max(initial=0))/MS)


def gate(angles,jump):
    return bool(max(abs(np.asarray(angles)))>=CAP and abs(jump)>=.20)
