"""Matched-frame sensitivity tools. No dispatch or device I/O."""
from math import comb
import numpy as np

GROUPS=('imu','leg','wheel','previous','cmd')
# Skip nothing in saved vectors. The archived ONNX drops four wheel positions.
COLUMNS=np.repeat([1,2,4,2,4,8,16],[6,12,4,12,4,16,3])


def swap(sim,real,mask,part='all'):
    if sim.shape!=(6,57) or real.shape!=sim.shape or not 0<=mask<32:raise ValueError('shape')
    rows={'all':slice(None),'now':slice(4,6),'history':slice(0,4)}[part]
    out=sim.copy()
    c=(COLUMNS&mask)!=0
    out[rows,c]=real[rows,c]
    return out


def shapley(loss):
    if len(loss)!=32 or not np.isfinite(loss).all():raise ValueError('missing subset')
    return np.array([sum((loss[j]-loss[j|i])/(5*comb(4,j.bit_count())) for j in range(32) if not j&i)
                     for i in (1,2,4,8,16)])


def slots(target,j):
    if j<60:raise ValueError('missing history')
    d=np.diff(target[j-60:j+1,:,:2],axis=0)
    ids=np.flatnonzero(np.any(d!=0,axis=(1,2)))[-6:]+j-59
    if len(ids)!=6 or ids[-1]!=j or not np.isin(j-ids[-2],[5,10]) or not np.all(np.diff(ids[:-1])==10):
        raise ValueError('irregular policy updates')
    return ids
