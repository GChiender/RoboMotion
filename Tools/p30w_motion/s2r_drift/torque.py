"""Measured readout model and equivalent physical scales. Readout gain is not a shaft calibration."""
import numpy as np
from itertools import product
I=.0089754
GRID=list(product([0.,.125,.25,.375],[0.,.25,.5,.75]))
TRAIN=('D1','CL2','CR1')
TEST=('D2','CL3','CR2')
SCALES=(1.,.5,.75,1.25,1.5,2.)
NAMES=('fit1','s050','s075','s125','s150','s200','gain050','lag5','lag6','ramp')
def physical(scale):
    if scale not in SCALES:raise ValueError('scale')
    return scale,.015*scale+I*(scale-1),.05*scale,.45*scale
def readout(u,v,f,b):
    return 1.5*(u[1:]-v[1:]-f*np.diff(u,axis=0))-b*np.diff(v,axis=0)
def choose(data):
    if set(data)!=set(TRAIN):raise ValueError('development only')
    x=np.stack(list(data.values()))
    if not np.isfinite(x).all() or np.min(x)<=0:raise ValueError('metric')
    r=x/x[:,:1]
    ok=np.all(r[:,:,1:].mean(2)<=1.05,axis=(0,2))
    cost=r[:,:,0,0].mean(0)
    return int(np.argmin(np.where(ok,cost,np.inf))),int(cost.argmin())
