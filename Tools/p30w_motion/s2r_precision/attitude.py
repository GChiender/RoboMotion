"""Offline small-angle decomposition in the board's yaw frame (degrees)."""
import numpy as np
import mujoco as mj

def design(yaw,session):
    y=np.deg2rad(yaw)
    if y.ndim!=1 or len(y)!=len(session) or not np.isfinite(y).all() or set(session)-{'C','D'}:
        raise ValueError('heading/session')
    a=np.zeros((len(y),2,6))
    a[:,:,:2]=np.eye(2)
    for row,k,r in zip(a,session,y):
        j=2 if k=='C' else 4
        u,v=np.cos(r),np.sin(r)
        row[:,j:j+2]=[[u,v],[-v,u]]
    return a.reshape(-1,6)

def estimate(yaw,session,effective):
    X=design(yaw,session)
    z=np.asarray(effective,dtype=float)
    if z.shape!=(len(yaw),2) or not np.isfinite(z).all() or len(z)<3 or set(session)!={'C','D'}:
        raise ValueError('missing reference')
    if np.linalg.cond(X)>20:
        raise ValueError('weak excitation')
    return np.linalg.lstsq(X,z.ravel(),rcond=None)[0]

def region(t,start,end,ms):
    i,j=t.searchsorted([start,end])
    if i<1 or j<=i or j>=len(t):return None
    dt=np.diff(t[i-1:j+1])
    if dt.min()<=0 or dt.max()>ms*1_000_000:return None
    return slice(i,j)

def rotate(pair):
    a,b=np.deg2rad(pair)
    x,y=np.cos([a,b])
    u,v=np.sin([a,b])
    return np.array([[y,v*u,v*x],[0.,x,-u],[-v,y*u,y*x]])

def floor_gravity(q,g):
    r=np.empty(9)
    mj.mju_quat2Mat(r,np.asarray(q,dtype=float))
    return r.reshape(3,3).T@g
