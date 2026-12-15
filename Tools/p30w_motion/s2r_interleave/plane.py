"""Signed contact heights in robot coordinates. Wheel order FL, FR, RL, RR."""
import numpy as np
from s2r_rgb.contact import RADIUS,HALF
from s2r_watch.fit_math import normal

DIAG=np.array([1.,-1.,-1.,1.])

def surface(centres,axes,n,side=1.,radius=RADIUS):
    if (centres.shape!=(4,3) or axes.shape!=(4,3) or n.shape!=(3,) or
        not np.isfinite(centres).all() or not 0<=side<=1 or
        not (abs(np.linalg.norm(axes,axis=1)-1)<1e-8).all() or not abs(np.linalg.norm(n)-1)<1e-8
        or not (abs(np.asarray(radius)-RADIUS)<.02).all()):
        raise ValueError('wheel or plane')
    az=axes@n
    if (abs(az)>=.95).any():raise ValueError('axial support')
    return centres@n-radius*np.sqrt(1-az*az)-side*HALF*abs(az)

def solve(centres,axes,side=1.,radius=RADIUS):
    """Remove common height and tilt, updating the active rim at each iteration."""
    n=np.array([0.,0.,1.])
    for i in range(12):
        h=surface(centres,axes,n,side,radius)
        az=axes@n
        ext=np.asarray(radius).reshape(-1,1)
        rim=centres-ext*(n-az[:,None]*axes)/np.sqrt(1-az[:,None]**2)-side*HALF*np.sign(az)[:,None]*axes
        a=rim-rim.mean(axis=0)
        _,s,v=np.linalg.svd(a,full_matrices=False)
        if s[1]<1e-6 or abs(v[2,2])<.9:raise ValueError('ill-conditioned plane')
        new=v[2]*np.sign(v[2,2])
        if np.linalg.norm(n-new)<1e-10:break
        n=new
    else:raise ValueError('unstable rim')
    return n,h-h.mean(),normal(rim[:,:2])

def regress(y,r,f):
    """h = delta * radial projection - k * projected supporting force."""
    X=np.column_stack((r,-f))
    if y.shape!=(len(r),) or not np.isfinite(X).all() or not np.isfinite(y).all() or np.linalg.matrix_rank(X)!=2:
        raise ValueError('unidentifiable')
    _,k=np.linalg.lstsq(X,y,rcond=None)[0]
    k=float(np.clip(k,0,.04))
    return float(r@(y+f*k)/(r@r)),k

def heading(deg):
    v=np.deg2rad(deg)
    x,y=np.cos(v),np.sin(v)
    return np.array([[x,y],[-y,x]])

def split(turns,observed):
    X=np.vstack([np.c_[np.eye(2),heading(y)] for y in turns])
    if len(turns)<2 or observed.shape!=(len(turns),2) or not np.isfinite(observed).all() or np.linalg.cond(X)>20:
        raise ValueError('weak excitation')
    return np.linalg.lstsq(X,observed.ravel(),rcond=None)[0]

def transfer(body,anchor,angle,target):
    if body.shape!=(2,) or anchor.shape!=(2,) or not np.isfinite([*body,*anchor,angle,target]).all():
        raise ValueError("anchor")
    return body+heading(target-angle)@(anchor-body)
