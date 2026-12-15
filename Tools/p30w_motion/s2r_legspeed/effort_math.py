"""Clock-safe held inputs and implicit Euler force partition for the B windows."""
import numpy as np
from s2r_response.drive_math import index as select,MS,require,rms

def drive(u,q,v):
    p,r,ff,kp,kd,cap=np.moveaxis(u,-1,0)
    return np.clip(ff+kp*(p-q)+kd*(r-v),-cap,cap)

def override(mode,offset,pd,reading,same_packet):
    require(mode in ('read20','pd20'),'measured diagnostic only')
    out=pd.copy()
    if offset<20*MS:
        out[:12]=(reading if mode=='read20' else same_packet)[:12]
    return out

def step_parts(mass,damping,forces):
    require(np.isfinite(forces).all(),'nonfinite force')
    dt=.0005
    return np.linalg.solve(mass+dt*np.diag(damping),forces*dt)
