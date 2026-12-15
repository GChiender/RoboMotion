from math import sin,cos,dist
from .steer import correct as previous
RATES={'微调':.22,'转向':.38}
def assist(rate,xy,goal,h,start,u):
    v=previous(xy,goal,h,start,u)
    if rate not in RATES.values():raise ValueError('unregistered rate')
    if u[0]<=0 or dist(goal,start)>.4:return v
    x,y=goal[0]-xy[0],goal[1]-xy[1]
    a=x*cos(h)+y*sin(h);b=-x*sin(h)+y*cos(h)
    if a<=.08 or abs(b)<=.045:return v
    side=min(1.,(abs(b)-.045)/.025)*(1 if b>0 else -1)
    offset=rate*side*min(1.,(a-.08)/.12)
    return [v[0],v[1],max(-.65,min(.65,v[2]+offset))]
