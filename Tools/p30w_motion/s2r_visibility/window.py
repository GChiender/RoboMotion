"""Time-only upper bound for an uninterrupted run, permitting an optimistic fresh start anywhere."""
import numpy as np
STEP=20_000_000
TTL=250_000_000

def spans(ready,deadlines,origin):
    if len(ready)!=len(deadlines) or not np.all(np.diff(ready)>0):
        raise ValueError('invalid sequence')
    return ready[1:]+(origin-ready[1:])%STEP<=deadlines[:-1]


def longest(edges):
    gaps=np.r_[-1,np.flatnonzero(~edges),len(edges)]
    return int(np.diff(gaps).max())
