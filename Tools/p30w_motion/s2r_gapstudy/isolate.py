"""Construct subsets in exact SR9 leg order. No publishing interface."""
from itertools import combinations
import numpy as np

LEGS=('FL','FR','RL','RR')
KINDS=('hip','thigh','calf')
AXES=tuple(f'{leg}_{kind}_joint' for kind in (*KINDS,'foot') for leg in LEGS)

def select(names,group):
    if tuple(names)!=AXES or not group or len(set(group))!=len(group):
        raise ValueError('invalid order or repeated selection')
    for labels in (LEGS*3,tuple(x for x in KINDS for _ in LEGS),AXES[:12]):
        if set(group)<=set(labels):
            return tuple(i for i,label in enumerate(labels) if label in group)
    raise ValueError('invalid axis')

def roster(names):
    yield 'native',()
    for family in (LEGS,KINDS):
        for size in range(1,len(family)):
            for group in combinations(family,size):
                yield '+'.join(group),select(names,group)
    for name in AXES[:12]:
        yield name,select(names,(name,))
    yield 'legs',select(names,LEGS)

def replace(prior,recorded,index):
    if (prior.shape!=recorded.shape or prior.ndim!=3 or prior.shape[1:]!=(16,6)
            or not set(index)<=set(range(12)) or len(index)!=len(set(index))
            or not np.isfinite(prior).all() or not np.isfinite(recorded).all()):
        raise ValueError('invalid target')
    v=prior.copy()
    v[:,index,:]=recorded[:,index,:]
    return v

def pairs(names):
    for leg in LEGS:
        for kinds in combinations(KINDS,2):
            keys=tuple(f'{leg}_{kind}_joint' for kind in kinds)
            yield leg+':'+'+'.join(kinds),select(names,keys)
