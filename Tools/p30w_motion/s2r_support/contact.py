"""Measure support, load and slip in offline P30W contact traces."""
import numpy as np

def ranges(mask,n):
    if mask.dtype!=bool or mask.ndim!=1 or n<1:raise ValueError("mask or duration")
    starts,stops=np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2).T
    return [(int(i),int(j)) for i,j in zip(starts,stops) if j-i>=n]

def slip(normal,energy):
    """Load-weighted horizontal contact speed RMS. Energy is sum(load * v²)."""
    if normal.shape!=energy.shape or not np.isfinite([normal,energy]).all() or (normal<0).any() or (energy<0).any():
        raise ValueError('invalid integrated measurements')
    return np.sqrt(energy.sum()/normal.sum()) if normal.sum()>0 else None

def torques(position,force,com):
    """Ground torque on the assembly in world axes, grouped by force component."""
    vertical=force.copy()
    vertical[:,:2]=0
    arm=position-com
    normal=np.cross(arm,vertical).sum(0)
    return normal,np.cross(arm,force).sum(0)-normal

def span_end(grid):
    dt=np.diff(grid)
    if not len(dt) or dt[0]<=0 or np.any(dt!=dt[0]):
        raise ValueError('expected uniform clock')
    return grid[-1]+dt[0]

def early(event,impact):
    return impact is None or event['confirmation_ms']<impact
