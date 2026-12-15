"""Offline inspection for unusually small frame changes. No command interface."""
import numpy as np

def score(before,after):
    both=np.stack((before,after))
    if both.shape!=(2,6,8) or not (np.isfinite(both).all() and (both>=0).all()):
        raise ValueError('6x8 nonnegative means required')
    a=both.max(axis=0)
    rectangle=(a[:-1,:-1]+a[1:,:-1]+a[:-1,1:]+a[1:,1:])*.25
    return float(np.median(a)),float(rectangle.min())

def detect(value,limit):
    if not (len(value)==len(limit)==2 and np.isfinite([value,limit]).all()
            and min(value)>=0 and min(limit)>0):
        raise ValueError('invalid score or threshold')
    return sum(1<<k for k in range(2) if value[k]<limit[k])

import cv2
from functools import lru_cache

def cells(im,mode):
    if im.dtype!=np.uint8 or not ((mode=='raw' and im.shape in ((480,640,3),(720,1280,3)))
                              or (mode=='mini' and im.shape==(54,96,3))):
        raise ValueError('unexpected frame format')
    # Average unsigned 8 bit luma with a floating accumulator to retain sub-level changes.
    step=16 if mode=='raw' else 2
    y=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    return y.reshape(len(y)//step,step,y.shape[1]//step,step).mean((1,3))

@lru_cache(None)
def boundaries(shape):
    x=np.arange(8)*shape[1]//8
    y=np.arange(6)*shape[0]//6
    count=np.outer(np.diff(np.r_[y,shape[0]]),np.diff(np.r_[x,shape[1]]))
    return x,y,count

def change(a,b):
    if a.shape!=b.shape or a.shape not in ((30,40),(45,80),(27,48)):
        raise ValueError('changed resolution')
    x,y,n=boundaries(a.shape)
    return np.add.reduceat(np.add.reduceat(np.abs(a-b),x,axis=1),y,axis=0)/n

def windows(t):
    """Indices ending a valid consecutive triple of (sequence, camera_ns, receive_ns)."""
    ok=False
    out=[]
    for j,(prev,curr) in enumerate(zip(t,t[1:]),1):
        current=(curr[0]==prev[0]+1 and 0<curr[1]-prev[1]<150_000_000 and curr[2]>prev[2])
        if ok and current:out.append(j)
        ok=current
    return out

def calibrate(group,scores):
    data=np.asarray(scores)
    if (group!='B_video2' or data.ndim!=2 or data.shape[1]!=2 or len(data)==0
             or not (np.isfinite(data).all() and (data>0).all())):
        raise ValueError('require valid positive B scores')
    return tuple(map(float,data.min(axis=0)*.75))
