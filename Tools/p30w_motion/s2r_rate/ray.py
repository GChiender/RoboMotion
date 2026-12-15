"""Static background, body coordinates forward/left/up. No camera I/O."""
import numpy as np

def rays_after(u,initial,final,mount):
    return u@mount@initial.T@final@mount.T

def reciprocal(ab,ba):
    return [(i,j) for i,(j,d,e) in enumerate(ab) if d<.75*e and ba[j][0]==i and ba[j][1]<.75*ba[j][2]]

def frontier(t,target,horizon):
    if horizon<0:raise ValueError('forecast before last measurement')
    idx=int(t.searchsorted(target-horizon,side='right'))-1
    if idx<0:raise ValueError('measurement missing')
    return idx
