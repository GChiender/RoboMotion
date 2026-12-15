"""Flat ground, rotating local axes, body-local roll."""
import numpy as np
def axes(a):
    x,y,z=a
    h=np.hypot(x,y)
    if not np.isfinite([x,y,z]).all() or h<1.e-8:raise ValueError('wheel axis')
    return np.array([[y,-x],[x,y]])/h

def tilt(q,deg):
    q=np.asarray(q,dtype=float)
    if deg not in (-.25,0.,.25) or q.shape!=(4,) or not abs(np.linalg.norm(q)-1)<1.e-10:
        raise ValueError('roll setup')
    if not deg:return q.copy()
    w,x,y,z=q
    return np.cos(np.radians(deg)/2)*q+np.sin(np.radians(deg)/2)*np.array([-x,w,z,-y])

def project(normal,force,velocity,axle):
    n=np.asarray(normal,float)
    x,y=np.asarray(axle,float).T
    h=np.hypot(x,y)
    if (n<0).any() or (h<1.e-8).any():raise ValueError('negative load or vertical axis')
    def local(v):
        a,b=np.asarray(v,float).T
        return (a*y-b*x)/h,(a*x+b*y)/h
    f,l=local(force)
    u,v=local(velocity)
    result=np.column_stack([n,f,l,u,v,f*u,l*v])
    if not np.isfinite(result).all():raise ValueError('bad input')
    return result

def roll_moment(mode):
    if mode not in ('C05_v100','SR9','plus','minus','leftLoad','rightLoad'):raise ValueError('arm')
    return {'leftLoad':-2.,'rightLoad':2.}.get(mode,0.)

def sustained(q):
    x=np.asarray(q,float)
    if x.ndim!=1 or len(x)<3 or not np.isfinite(x).all():raise ValueError("incomplete triplet")
    return float(np.lib.stride_tricks.sliding_window_view(abs(x),3).min(1).max())
