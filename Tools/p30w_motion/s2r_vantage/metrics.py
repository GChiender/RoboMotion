"""Post-hoc entry and yaw-invariant clearance metrics. Never consumed by the controller."""
import numpy as np
from s2r_watch.evaluate import settled
from s2r_rgb.inputs import require


def stationary(index,xy,spin,permit,high,cmd):
    return settled(index,xy,spin,permit,cmd) and settled(index,xy,spin,high,cmd)


def scenario(spec,c,q,present,inside,x,y,ob,cmd,ticks,xy,spin):
    from s2r_impact.score import episodes
    n=len(ticks)
    active=ob[:n,17]
    high=np.array([v['graph'] for v in ticks])
    events=episodes(inside[:-1],active,ob[:n,7])
    for e in events:
        e['still']=int(stationary(e['start'],xy,spin,active,high,cmd))
    if not c['target']:
        require(not present.any() and not events,'unexpected target')
        return None,None,None,events
    require(present.any(),'missing position')
    d=1000*np.hypot(x-q[:,0],y-q[:,1])
    zone=present & (d<=1000*(np.hypot(.497,.308)+.14))
    m=zone[:-1].reshape(n,40).sum(axis=1)*.5
    px=x[present];py=y[present]
    w,h=spec['size']
    clearance=np.minimum.reduce([px,py,w-px,h-py])
    for l,b,r,t,_ in spec['boxes']:
        dx=np.maximum(0,np.maximum(l-px,px-r))
        dy=np.maximum(0,np.maximum(b-py,py-t))
        clearance=np.minimum(clearance,np.hypot(dx,dy))
    return float(d[present].min()),float(m@active),float(1000*(clearance.min()-.14)),events
