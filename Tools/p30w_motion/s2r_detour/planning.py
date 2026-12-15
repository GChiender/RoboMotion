"""Offline grid restriction derived only from the original static itinerary."""
from math import hypot,dist
from patrol30 import route
from s2r_rgb.inputs import require


def exclusion(scene,width=10):
    require(type(width) is int and width in (10,12),'unapproved overlay')
    x,y=scene['start']
    a,b=route.itinerary(scene)[0][0]
    size=hypot(a-x,b-y)
    require(size>0,'first edge')
    c,s=(a-x)/size,(b-y)/size
    cells=[]
    for i in range(-width,width+1):
        u=x+1.04*c-.08*i*s
        v=y+1.04*s+.08*i*c
        cells.append([u-.04,v-.04,u+.04,v+.04,1.])
    return cells


def diverted(scene,width=10):
    marked=dict(scene,boxes=scene['boxes']+exclusion(scene,width))
    result=route.itinerary(marked)
    prev=scene['start']
    for line,end in zip(result,[*scene['points'],prev],strict=True):
        for p in line:
            require(route.clear(marked,prev,p),'invalid leg')
            prev=p
        require(dist(prev,end)<1.e-10,'off goal')
    require(sum(map(len,result))+3<=48,'task budget')
    return result


def prepare(scene,width=10):
    try:legs=diverted(scene,width)
    except ValueError as err:
        if str(err)!='no route':raise
        return dict(status='REVIEW',reason='no route',cells=exclusion(scene,width),legs=None)
    return dict(status='SIMULATE',reason='connected',cells=exclusion(scene,width),legs=legs)
