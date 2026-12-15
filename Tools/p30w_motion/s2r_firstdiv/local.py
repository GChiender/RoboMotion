"""Local switch test: pre-switch observations once, then only simulated state."""
import numpy as np
from .observe import require
def past(tape,ts,stop):
    require(len(tape)==len(ts) and len(ts)>0 and ts[0]<stop and np.all(np.diff(ts)>0),'past')
    return tape[:ts.searchsorted(stop)]
def age(first,last,step):
    require(first>last and step>0,'age')
    return int((first-last+step-1)//step)
def held_control(tape,initial,n):
    require(n>=0 and len(tape)==1+n//40,'ordering')
    out=tape[-1].copy()
    if n%40<8:out[:4]=(initial if len(tape)==1 else tape[-2])[:4]
    return out

def forked(cut,clock,t,u,st,action):
    from s2r_hipphase.plant_math import arm_tape
    # A virtual tail extends the final known command until the first generated
    # target takes effect. Never interpolate to a post-cut board target.
    n=t.searchsorted(cut)
    require(n>0 and 0<cut-t[n-1]<=4_000_000,'missing prehistory')
    tx=np.r_[t[:n],clock[-1]]
    known=np.concatenate([u[:n],u[n-1:n]])
    return arm_tape('free',cut,clock,tx,known,st,action)
