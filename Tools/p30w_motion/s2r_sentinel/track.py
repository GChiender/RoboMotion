"""Earlier approach in the world only. The extra range veto has no access to the clock."""
from math import cos,sin,dist,atan2
from patrol30 import route
from s2r_impact.scene import cross as original
from s2r_impact.sector import visible as native


def cross(c,origin,age):
    t=age-c['start']
    if origin is not None and c['target'] and -c['lead']<=t<0:
        x,y,h=c['anchor']
        d=c['distance']
        b=(t-720)*.001*c['side']
        return x+d*cos(h)-b*sin(h),y+d*sin(h)+b*cos(h)
    return original(c,origin,age)


def frame(cfg,site):
    x,y=cfg['home']
    a,b=cfg['closures'][site]['legs'][0][0]
    return x,y,atan2(b-y,a-x)


def observed(scene,anchor,mode,pose,point):
    if mode not in ('native','wide','screen'):raise ValueError('sensor')
    if not native(pose,point):return False
    if point is None or mode=='native':return True
    x,y,h=anchor
    if mode=='screen' and abs((point[1]-y)*cos(h)-(point[0]-x)*sin(h))>1.32:return True
    return dist(pose[:2],point)>3.4+1e-10 or not route.clear(scene,pose[:2],point,.000001)


def cap(scene,c):
    start=c['start']
    p=original(c,True,start)
    for n in range(2000,-1,-20):
        if route.clear(scene,p,cross(dict(c,lead=n),True,start-n),.14):return n
    raise ValueError('initial footprint out of bounds')
