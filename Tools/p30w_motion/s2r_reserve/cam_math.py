"""Bearing kinematics and angular integration, x forward, y left, z up."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

NOMINAL={'video2':np.array([[0.,-1,0],[0,0,-1],[1,0,0]]),
         'video0':np.array([[0.,1,0],[0,0,-1],[-1,0,0]])}
CENTER=np.array([319.5,179.5])


def mount(name,u):
    if name not in NOMINAL:raise ValueError('camera')
    return Rot.from_rotvec(np.radians(u)).as_matrix()@NOMINAL[name]


def ray(x,f,k):
    v=(x-CENTER)/f
    out=np.column_stack((v,1+k*np.sum(v*v,axis=1)))
    return out/np.linalg.norm(out,axis=1)[:,None]


def rolling(y,t,d):
    return t+d*(y/359.-.5)


class Integral:
    """ms from first local sample and rad/s. Use a piecewise linear rate on measured times."""
    def __init__(self,t,w):
        dt=np.diff(t)
        if not (len(t)>2 and np.all((dt>0)&(dt<=6)) and w.shape==(len(t),3) and np.isfinite(w).all()):
            raise ValueError('bad angular stream')
        self.t=t
        self.w=w
        self.slope=np.diff(w,axis=0)/dt[:,None]
        self.cum=np.vstack([np.zeros(3),np.cumsum((w[1:]+w[:-1])*.5*dt[:,None],axis=0)])

    def at(self,x):
        if not np.all((x>=self.t[0])&(x<=self.t[-1])):raise ValueError('outside window')
        j=np.clip(np.searchsorted(self.t,x)-1,0,len(self.t)-2)
        u=(x-self.t[j])[:,None]
        return self.cum[j]+u*(self.w[j]+.5*u*self.slope[j])

    def __call__(self,s,e):
        if np.any(e<=s):raise ValueError('order')
        return .001*(self.at(e)-self.at(s))


def delta(t,w,s,e):
    return Integral(t,w)(s,e)


def crossres(a,b,w):
    n=np.linalg.norm(w,axis=1)/2
    scale=np.divide(np.tan(n),n,out=np.ones_like(n),where=n>0)
    return b-a+np.cross(w*scale[:,None],(a+b)/2)


def estimate(a,b,m):
    """Fit a common angular increment, robust to isolated translation or tracking errors."""
    if len(a)<8 or a.shape!=b.shape:raise ValueError('few')
    mid=(a+b)*.5
    d=b-a
    v=np.cross(d,mid)
    r=np.sum(mid**2,axis=1)
    weights=np.ones(len(a))
    for _ in range(5):
        h=np.eye(3)*(weights@r)-(mid.T*weights)@mid
        if np.linalg.cond(h)>1e4:raise ValueError('degenerate')
        w=np.linalg.solve(h,weights@v)
        error=np.linalg.norm(d+np.cross(w,mid),axis=1)
        scale=max(.002,1.5*np.median(error))
        weights=1/(1+(error/scale)**2)
    norm=np.linalg.norm(w)
    if norm>0:w=w*(2*np.arctan(norm/2)/norm)
    return w@m
