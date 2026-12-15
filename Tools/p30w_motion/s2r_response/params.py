from itertools import product
import numpy as np
from s2r_pivot.free import require,MS
BASE=(0.,0.,4.5)
GRID=[BASE]+[z for z in product((0.,.02,.05),(0.,.004,.012),(4.5,2.25,0.)) if z!=BASE]

def change(m,axes,cfg):
    a=np.asarray(axes)
    require(a.shape==(16,) and len(set(a))==16 and cfg in GRID and
        np.all(m.dof_armature[a]==np.r_[[.59]*4,np.zeros(12)]) and
        np.all(m.dof_frictionloss[a]==np.r_[np.zeros(4),[4.5]*8,np.zeros(4)]),'unexpected motor parameters')
    m.dof_armature[a[4:12]]=cfg[0]
    m.dof_armature[a[12:]]=cfg[1]
    m.dof_frictionloss[a[4:12]]=cfg[2]

def local_times(clock,queries,limit):
    require(clock.ndim==1 and len(clock)>0 and np.all(np.diff(clock)>0) and
            clock.dtype.kind==queries.dtype.kind=='i' and queries.size>0,'clocks')
    i=clock.searchsorted(queries,'right')-1
    require(i.min()>=0 and (queries-clock[i]).max()<=limit,'stale sample')
    return i

def normalized(errors):
    z=np.asarray(errors,dtype=float)
    require(z.ndim==3 and z.size and np.all(np.isfinite(z)) and np.all(z>=0) and (z[0]>0).all(),'invalid error matrix')
    return (z/z[0]).mean(axis=(1,2))

def rank(errors):
    return int(normalized(errors).argmin())
