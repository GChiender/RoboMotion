"""Simulation-side extension only. The control path can only see delivered measurements."""
from math import cos,sin
from s2r_jointloop import sight
from s2r_impact.scene import cross as original


def cross(c,origin,age):
    if origin is None or not c['target']:return None
    t=age-c['start']
    if -900<=t<0 or 1640<=t<2540:
        y=(t-720 if t<0 else 3260-t)*c['side']/1000
        x=c['distance']
        a,b,h=c['anchor']
        return a+x*cos(h)-y*sin(h),b+x*sin(h)+y*cos(h)
    return original(c,origin,age)


def wide(pose,point):
    if point is None:return True
    x,y=sight.coords(pose,point)
    return not(-.4<=round(x,2)<=1.9 and abs(round(y,2))<=1.65)
