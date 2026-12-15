"""Synthetic orthographic depth in millimetres. Projectors do not make decisions."""
from itertools import pairwise
import numpy as np
from s2r_hipphase.frame_delay import require

def rays(size,leg,view):
    require(view in ('a','b','shift','tilt'),'unrecognized rig')
    shift,slope,radius=(.5,0.,.8) if view=='a' else (0.,.05,.5)
    if view=='shift':slope=0.
    if view=='tilt':shift=.5
    x,y=[(np.arange(round(n*40))+shift)/40 for n in size]
    mask=np.zeros((len(y),len(x)),bool)
    for (u,v),(a,b) in pairwise(leg):
        dx,dy=a-u,b-v
        s=dx**2+dy**2
        require(s>0,'leg')
        t=np.clip(((x-u)*dx+(y[:,None]-v)*dy)/s,0,1)
        mask|=(x-u-dx*t)**2+(y[:,None]-v-dy*t)**2<radius**2
    rows,cols=np.where(mask)
    require(len(rows),'empty')
    return x[cols],y[rows],slope

def depth(rig,boxes):
    """At height z a ray passes (x+s*z, y+s*z). First return is highest intersection."""
    x,y,s=rig
    h=np.zeros_like(x)
    for a,b,c,d,top in boxes:
        require(a<c and b<d and 0<top<3.6,'box')
        if not s:
            hit=(a<=x)&(x<=c)&(b<=y)&(y<=d)
            h[hit]=np.maximum(h[hit],top)
        else:
            lower=np.maximum(0,np.maximum((a-x)/s,(b-y)/s))
            upper=np.minimum(top,np.minimum((c-x)/s,(d-y)/s))
            h=np.maximum(h,np.where(upper+1e-10>=lower,upper,0.))
    return (3600-np.rint(h*1000)).astype(np.uint16)[None,:]
