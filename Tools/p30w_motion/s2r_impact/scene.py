"""Virtual crossing in an invariant external time and coordinate system."""
from math import cos,sin
from s2r_visibility.fixture import cross as old

def cross(c,origin,age):
    if origin is None or age<c['start'] or c['kind']=='empty':return None
    if c['kind']=='sudden':return old(c,c['anchor'],age)
    t=age-c['start']
    x,y,h=c['anchor']
    if c['kind']=='lead':
        if 1840<=t<2540 or t>=4380:return None
        b=(t%2540-1120)*.001*c['side']*(1 if t<2540 else -1)
        r=c['distance']
    elif c['kind']=='fringe':
        if t>=600:return None
        r=.35+.00030*t
        b=-.96*c['side']
    else:raise ValueError('case')
    return x+r*cos(h)-b*sin(h),y+r*sin(h)+b*cos(h)
