"""Finite perturbations of simulated position inputs only."""
import numpy as np
from itertools import permutations
from .motion import check

GROUPS=('FL','FR','RL','RR','wheels')

def shares(x):
    check(x.shape==(32,) and np.isfinite(x).all(), 'full design')
    changes=np.empty((120,5))
    for n,order in enumerate(permutations(range(5))):
        bits=0
        for i in order:
            nxt=bits | (1<<i)
            changes[n,i]=x[nxt]-x[bits]
            bits=nxt
    result=np.column_stack((changes.mean(axis=0),changes.min(axis=0),changes.max(axis=0)))
    check(abs(result[:,0].sum()-(x[-1]-x[0]))<1.e-9, 'decomposition')
    return result
