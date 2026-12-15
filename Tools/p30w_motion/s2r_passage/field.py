"""World fixtures and synthetic observations only. No policy or executor access to the clock."""
from math import dist
from s2r_impact.scene import cross as original
from s2r_impact.sector import visible as clear
from .occlude import visible

DURATION={.8:5000,1.25:3200}
LEAD={.8:1450,1.25:928}


def cross(c,origin,age):
    if not c['speed']:return original(c,origin,age)
    u=age-c['start']
    if origin is None or not c['target'] or u<0 or u>DURATION[c['speed']]:return None
    x,y,h=c['anchor']
    if h!=0:raise ValueError('non-vertical crossing')
    return x+c['distance'],y+c['side']*(-2+u*c['speed']/1000)


def free(boxes,wide,pose,pt):
    if pt is None:return True
    if clear(pose,pt) and (not wide or dist(pose[:2],pt)>3.4):return True
    return not visible(boxes,pose,pt)
