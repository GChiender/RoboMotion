"""Offline high-level terminal approach. No hardware or map identifiers."""
from collections import deque
import math
import numpy as np

ACTIONS=(0.,-.07,.07,-.14,.14)
THRESHOLD=.75
REG=40.
LABELS=('forward_mm','lateral_mm','error_deg','yaw_200_deg','yaw_80_deg','side_200_mm',
        'side_80_mm','progress_200_mm','sin_h','cos_h')

def adjust(raw,remaining,action,permit):
    if not permit:return [0.,0.,0.]
    if (len(raw)!=3 or not all(math.isfinite(a) for a in (*raw,remaining)) or
        type(action)!=int or action<0 or action>=len(ACTIONS)):raise ValueError('bad action')
    cmd=list(raw)
    if cmd[0]>0 and .04<remaining<.12 and action:
        scale=min(1.,(.12-remaining)/.02,(remaining-.04)/.02)
        cmd[2]=max(-.65,min(.65,cmd[2]+scale*ACTIONS[action]))
    return cmd

def choose(gains,observed=True):
    if not observed or len(gains)!=5 or not np.isfinite(gains).all():return 0
    best=int(np.argmax(gains))
    return best if gains[best]-gains[0]>THRESHOLD else 0

def components(x,y,theta,xy,h):
    a,b=xy[0]-x,xy[1]-y
    u,v=math.cos(h),math.sin(h)
    return (a*u+b*v,b*u-a*v,math.degrees(math.atan2(math.sin(h-theta),math.cos(h-theta))))

def features(trace,h):
    z,a,b=trace[-1],trace[-5],trace[-11]
    return np.asarray([1000*z[0],1000*z[1],z[2],b[2]-z[2],a[2]-z[2],
        1000*(b[1]-z[1]),1000*(a[1]-z[1]),1000*(b[0]-z[0]),math.sin(h),math.cos(h)])

def design(x):
    x=np.atleast_2d(x)
    i,j=np.triu_indices(x.shape[1])
    return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]])

def train(x,cost):
    x,cost=np.asarray(x),np.asarray(cost)
    if (x.ndim!=2 or x.shape[1]!=len(LABELS) or len(x)<30 or cost.shape!=(len(x),5)
        or not np.isfinite(x).all() or not np.isfinite(cost).all()):raise ValueError('training input')
    center=x.mean(0)
    spread=x.std(0).clip(min=.00001)
    z=design((x-center)/spread)
    prior=np.diag(np.r_[0.,np.full(z.shape[1]-1,REG)])
    weights=np.linalg.solve(z.T@z+prior,z.T@(cost[:,[0]]-cost))
    return dict(center=center,spread=spread,weights=weights,low=x.min(0),high=x.max(0))

def predict(model,x):
    if not np.isfinite(x).all():return 0,False,np.zeros(5)
    ok=bool((x>=model['low']).all() and (x<=model['high']).all())
    gains=design((x-model['center'])/model['spread'])[0]@model['weights']
    return choose(gains,ok),ok,gains

class Terminal:
    def __init__(self,model):
        self.model=model
        self.target=None
        self.trace=deque(maxlen=11)
        self.action=0
        self.used=False
        self.decision=None
    def tick(self,x,y,theta,goal,h,raw,permit):
        self.decision=None
        a=components(x,y,theta,goal,h)
        target=(*goal,h)
        if not permit or raw[0]<=0 or self.target!=target:
            self.trace.clear()
            self.target=target
            self.action=0
            self.used=False
        if permit and raw[0]>0:
            self.trace.append(a)
            if len(self.trace)==11 and not self.used and self.trace[-2][0]>.12>=a[0]>.04:
                self.used=True
                state=features(self.trace,h)
                if self.model is not None:
                    self.action,eligible,gains=predict(self.model,state)
                else:eligible,gains=False,np.zeros(5)
                self.decision=(state,eligible,gains)
        return adjust(raw,a[0],self.action,permit)
