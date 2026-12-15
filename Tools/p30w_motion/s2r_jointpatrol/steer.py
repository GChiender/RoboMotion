"""Small final-segment correction upstream of the unchanged speed and permit limits."""
from math import cos,sin,hypot,copysign,isfinite

def correct(xy,goal,h,start,u):
    if not all(map(isfinite,(*xy[:2],*goal,h,*start,*u))):raise ValueError('non-finite')
    if u[0]<=0 or hypot(goal[0]-start[0],goal[1]-start[1])>.40:return u
    x,y=goal[0]-xy[0],goal[1]-xy[1]
    a=x*cos(h)+y*sin(h)
    b=-x*sin(h)+y*cos(h)
    if not .024<a<.18 or abs(b)<=.045:return u
    rate=min(2.6*abs(b),.115)*min(1.,(a-.024)/.12)
    if abs(u[1])>=rate or u[1]*b<0:return u
    return [u[0],copysign(rate,b),u[2]]
