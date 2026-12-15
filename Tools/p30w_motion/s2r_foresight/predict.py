"""Preflight uses the metric map and static camera model, never survey or run IDs."""
from copy import deepcopy
from math import atan2,cos,sin,radians,tan
from PIL import Image
from s2r_unseen import detour
from s2r_unseen.rooms import geom
from s2r_lighting.scene import Room
from s2r_jointloop.sight import interpret
from s2r_blind.observe import classify
SLOPE=radians(2.25)
OFFSETS=(-4,-2,0,2,4)
def survey(m,c):
    room=Room(m)
    previous=m['start'];alerts=[]
    for i,path in enumerate(c['legs'],1):
        for j,(x,y) in enumerate(path,1):
            theta=atan2(y-previous[1],x-previous[0])
            previous=x,y
            for cam in (0,1):
                hits=[]
                for deg in OFFSETS:
                    yaw=(theta+radians(deg))/2
                    a,b=cos(yaw),sin(yaw)
                    u,v=cos(SLOPE/2),sin(SLOPE/2)
                    q=[x,y,.562+(m['size'][0]-x)*tan(SLOPE),u*a,v*b,v*a,u*b]
                    image=Image.fromarray(room.frame(q,cam))
                    if classify(image,interpret(image))==2:hits.append(deg)
                if len(hits)>=3:
                    alerts.append(dict(leg=i,index=j,cam=cam,x=x,y=y,angles=hits))
    return alerts

def suggest(m,c):
    out=dict(action='REVIEW',closure=None,hazards=[],alternative=[],why='unverified')
    if c.get('status')!='SIMULATE' or c.get('reservation')!=geom.area(True) or not geom.planner.allowed(m,c['reservation'],c['legs']):
        return out
    alerts=survey(m,c)
    if not alerts:return dict(out,action='ORIGINAL',closure=deepcopy(c),why='nominal')
    out['hazards']=alerts
    if any(z['leg']!=3 for z in alerts):return dict(out,why='other leg')
    try:alt=detour.route(m,c)
    except ValueError:return dict(out,why='corridor')
    other=survey(m,alt)
    if other:return dict(out,alternative=other,why='second route')
    return dict(out,action='EAST',closure=alt,why='alternate')
