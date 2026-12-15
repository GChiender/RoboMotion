"""Compare tangential contact impedance with wheel consistency; independent of the yaw objective."""
import numpy as np
DEV=('CL2','CL3','CR1','CR2')
GRID=[(v,m) for m in (.7,.5,.9) for v in (100.,10.,3.,1.,.3,.1,.03,.01)]
def parameters(i):
    if type(i) is not int or not 0<=i<len(GRID):raise ValueError('unknown contact pair')
    return GRID[i]

def pool(data):
    if set(data)!=set(DEV):raise ValueError('exactly C')
    x=[np.asarray(data[k]) for k in DEV]
    if not all(a.ndim==1 and len(a)>0 and np.isfinite(a).all() and a.min()>=0 for a in x):
        raise ValueError('valid residuals required')
    return float(np.median(np.concatenate(x)))

def nearest(rows,value):
    if not rows or len({r['subject'] for r in rows})!=len(rows) or not np.isfinite(value):
        raise ValueError('reference')
    if not all(np.isfinite(r['error']) for r in rows):raise ValueError('non-finite')
    return min(rows,key=lambda r:(abs(r['error']-value),r['subject']))['subject']
