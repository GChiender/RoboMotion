"""Reflection-constrained heading forecast for simulation experiments."""
import math
import numpy as np
from s2r_mission import controller as c
from s2r_horizon.gate import Screen

PERM=[0,2,1,4,3]
PARITY=[1,-1,-1,-1,-1,-1,-1,1,-1,1]
def reflect(x):
    x=np.asarray(x,float)
    if x.ndim not in (1,2) or x.shape[-1]!=10 or not np.isfinite(x).all():raise ValueError('state')
    return x*PARITY

def mirror_arm(a):
    if type(a)!=int or not 0<=a<5:raise ValueError('action')
    return PERM[a]

def fit(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or len(x)<30 or y.shape!=(len(x),5) or not np.isfinite(y).all():raise ValueError('labels')
    xb=np.vstack([x,reflect(x)])
    yb=np.vstack([y,-y[:,PERM]])
    mean=xb.mean(0);spread=xb.std(0).clip(min=1.e-5)
    z=c.design((xb-mean)/spread)
    ridge=np.diag(np.r_[0.,np.full(z.shape[1]-1,c.REG)])
    coef=np.linalg.solve(z.T@z+ridge,z.T@yb)
    return dict(center=mean,spread=spread,weights=coef,low=x.min(0),high=x.max(0))

def predict(model,x):
    x=np.asarray(x,float)
    if x.shape!=(10,):raise ValueError('single state')
    mirror=reflect(x)
    inside=any(((a>=model['low'])&(a<=model['high'])).all() for a in (x,mirror))
    return inside,c.design((x-model['center'])/model['spread'])[0]@model['weights']

def propose(old,inside,yaw):
    if old or not inside or len(yaw)!=5 or not np.isfinite(yaw).all() or abs(yaw[0])<3:return old
    # A positive error is goal minus heading and calls for a positive turn.
    a,b=(2,4) if yaw[0]>0 else (1,3)
    best=min((a,b),key=lambda i:abs(yaw[i]))
    return best if yaw[0]**2-yaw[best]**2>c.THRESHOLD else 0

def factory(new):
    class Forecast(Screen):
        def tick(self,x,y,theta,goal,h,raw,permit):
            cmd=super().tick(x,y,theta,goal,h,raw,permit)
            if self.decision:
                state=self.decision[0]
                inside,pred=predict(new,state)
                self.action=propose(self.action,inside,pred)
                cmd=c.adjust(raw,c.components(x,y,theta,goal,h)[0],self.action,permit)
            return cmd
    return Forecast
