"""Select the first segment from a static map, without any scene event information."""
from math import dist,hypot
from patrol30 import route
from s2r_detour.planning import exclusion,prepare
from s2r_rgb.inputs import require


def turn(scene,cells,legs):
    origin=scene['start']
    x,y=origin
    a=cells[-1][0]-cells[0][0]
    b=cells[-1][1]-cells[0][1]
    first=legs[0][0]
    direction=1 if a*(first[0]-x)+b*(first[1]-y)>=0 else -1
    choices=[]
    for i in range(-11,12):
        for j in range(-11,12):
            length=hypot(i,j)/5
            if not 1.4<=length<=2.2:continue
            dot=(a*i+b*j)*direction/hypot(a,b)/(5*length)
            if dot<.985:continue
            w=[(round(x*5)+i)/5,(round(y*5)+j)/5]
            if route.clear(scene,origin,w):
                choices.append((-round(dot,9),round(abs(length-1.8),9),w))
    for _,_,w in sorted(choices):
        try:
            path=route.itinerary(dict(scene,points=[w,*scene['points']]))
        except ValueError as exc:
            if str(exc)=='no route':continue
            raise
        if len(path[0])==1 and sum(map(len,path))+3<=48:
            return [path[0]+path[1],*path[2:]]
    raise ValueError('no tangent')


def plan(scene,x,tangent):
    require(type(x) in (float,int) and x in (.8,1.) and type(tangent) is bool and
            scene['start']==[1.,4.],'unsupported station')
    home=[x,4.]
    cells=exclusion(scene)
    env=dict(scene,boxes=scene['boxes']+cells,start=home)
    try:
        legs=route.itinerary(env)
        if tangent:legs=turn(env,cells,legs)
    except ValueError as exc:
        if str(exc) not in ('no route','no tangent'):raise
        return dict(status='REVIEW',reason=str(exc),cells=cells,legs=None)
    p=home
    for path,goal in zip(legs,[*scene['points'],home],strict=True):
        for w in path:
            require(0<dist(p,w)<2.600001 and route.clear(env,p,w),'invalid path')
            p=w
        require(dist(goal,p)<1e-8,'waypoint')
    require(sum(map(len,legs))+3<=48,'budget')
    return dict(status='SIMULATE',reason='connected',cells=cells,legs=legs)
