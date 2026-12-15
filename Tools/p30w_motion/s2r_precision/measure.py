"""Derive physical zero-command motion without consulting simulated receipts."""
import numpy as np
from s2r_jointloop.land import CALIBRATION
from .optics import CAL

def check_lens(row,sensor):
    mode=row.get('mode')
    if mode not in ('lens','late','steer','drag'):return False
    return row.get('calibration')==sensor==(CALIBRATION if mode=='drag' else CAL)

def efforts(speed,clipped):
    valid=(abs(speed).max(1)<=.25)&clipped
    time=np.arange(len(valid))
    length=time-np.maximum.accumulate(np.where(valid,-1,time))
    return np.clip(-.6*np.clip(length-2,0,10)[:,None]*speed,-1.2,1.2)

def holds(t,stop,poses):
    if (len(t)!=len(poses) or len(stop)!=len(t) or not (np.diff(t)==20).all()
        or not np.isfinite(poses).all() or not np.isin(stop,[0,1]).all()
        or not np.allclose(np.linalg.norm(poses[:,3:7],axis=1),1.,atol=1.e-4)):
        raise ValueError('incomplete ticks')
    w,x,y,z=poses[:,3:7].T
    heading=np.unwrap(np.arctan2(2*(w*z+x*y),1.-2*(z*z+y*y)))
    groups=np.flatnonzero(np.diff(np.r_[0,stop,0])).reshape(-1,2)
    out=[]
    for a,b in groups:
        mm=np.linalg.norm(poses[a:b,:2]-poses[a,:2],axis=1)*1000
        degrees=np.abs(np.degrees(heading[a:b]-heading[a]))
        over=np.flatnonzero((mm>50)|(degrees>5))
        out.append(dict(start=int(t[a]),last=int(t[b-1]),peak_mm=mm.max(),peak_deg=degrees.max(),
                   end_mm=mm[-1],end_deg=degrees[-1],first_over=int(t[a+over[0]]) if len(over) else None))
    return out
