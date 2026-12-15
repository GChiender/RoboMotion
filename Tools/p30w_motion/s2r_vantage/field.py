"""Build an adversarial world from the proposed route, never from measured motion."""
from math import hypot,atan2
from patrol30 import route


def flank(scene,leg,old,side):
    x,y=scene['start']
    a,b=leg[0]
    dx,dy=a-x,b-y
    length=hypot(dx,dy)
    dx,dy=dx/length,dy/length
    def xy(v):return x+1.4*dx-v*dy,y+1.4*dy+v*dx
    for i in range(11):
        for z in {0} if i==0 else (-i,i):
            v=z*.02
            if route.clear(scene,xy(v-.72),xy(v+.72),.14):
                return dict(old,side=side,anchor=[x-v*dy,y+v*dx,atan2(dy,dx)],
                            distance=1.4,line_offset=v)
    raise ValueError('insufficient crossing space')
