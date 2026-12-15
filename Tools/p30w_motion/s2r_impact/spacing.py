"""Post-run ground truth only, in metres. No imports into the controller."""
import numpy as np
from s2r_async.ground_score import yaw

def gap(x,y):
    """Signed clearance of a radius .14 m disk to the 2D robot box."""
    a,b=np.abs(x)-.497,np.abs(y)-.308
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('bad target')
    return np.hypot(np.maximum(0,a),np.maximum(0,b))+np.minimum(0,np.maximum(a,b))-.14

def travel(q):
    """Largest displacement of any one corner relative to its initial position."""
    a=yaw(q)
    cs=np.cos(a)-np.cos(a[0]);sn=np.sin(a)-np.sin(a[0])
    x=q[:,0]-q[0,0];y=q[:,1]-q[0,1]
    return np.maximum.reduce([np.hypot(x+i*cs-j*sn,y+i*sn+j*cs)
        for i in (-.497,.497) for j in (-.308,.308)])

def world(c,time):
    """Independent vector reconstruction on the integrator grid."""
    t=np.asarray(time)-c['start']
    x,y,h=c['anchor']
    if c['kind']=='fringe':
        lateral=np.full(t.shape,-.96*c['side'])
        f=.35+.0003*t
        present=(0<=t)&(t<600)
    else:
        extra=400 if c['kind']=='lead' else 0
        lateral=np.where(t<2540,t-720-extra,3260+extra-t)*c['side']/1000
        f=c['distance']
        present=(((0<=t)&(t<1440+extra))|((2540<=t)&(t<3980+extra)))&c['target']
    return (x+f*np.cos(h)-lateral*np.sin(h),y+f*np.sin(h)+lateral*np.cos(h),present)

def inspect(c,q):
    if q.shape!=(10401,7) or not np.isfinite(q).all():raise ValueError('short world clock')
    t=np.arange(len(q))*.5
    x,y,visible=world(c,t)
    dx=x-q[:,0];dy=y-q[:,1];h=yaw(q)
    forward=dx*np.cos(h)+dy*np.sin(h)
    across=-dx*np.sin(h)+dy*np.cos(h)
    inside=visible&(np.round(forward,2)>=-.4)&(np.round(forward,2)<=1.90)
    zone=inside&(np.abs(np.round(across,2))<=.84)
    expanded=inside&(np.abs(np.round(across,2))<=1.10)
    return visible,zone,expanded,np.where(visible,gap(forward,across),np.inf),forward,across
