"""Isolate effective hip delay, in board clock time."""
import numpy as np


def half_step(t, tau, delta):
    if (len(t)!=len(tau) or not len(t) or not np.isfinite(tau).all()
            or not np.isfinite(delta) or np.any(np.diff(t)<=0)
            or np.any(np.diff(t)>4_000_000)):
        raise ValueError('missing or invalid readback')
    ref=tau[(t>=-30_000_000)&(t<0)]
    if t[0]>-26_000_000 or len(ref)<6 or abs(delta)<=np.ptp(ref):
        raise ValueError('weak or incomplete reference')
    post=(t>=0)&(t<30_000_000)
    hit=(tau[post]-np.median(ref))/delta>=.5
    ids=np.flatnonzero(hit[:-2]&hit[1:-1]&hit[2:])
    if not len(ids):
        raise ValueError('unconfirmed half step')
    return float(t[post][ids[0]]/1e6)
