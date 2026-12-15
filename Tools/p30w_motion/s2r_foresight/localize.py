"""Offline local image matching. Inputs exclude the robot state."""
import numpy as np

def latest(pairs,now):
    if pairs.ndim!=2 or pairs.shape[1]!=6:raise ValueError('rows')
    rows=pairs[pairs[:,3]<=now]
    if not len(rows) or not np.isfinite(rows).all():raise ValueError('no delivery')
    idx=rows[:,0].max()
    latest=rows[rows[:,0]==idx]
    if (len(latest)!=2 or list(latest[:,1])!=[0,1] or int(idx)!=idx or
            np.any(latest[:,5]!=1) or latest[1,4]!=0 or latest[0,3]!=latest[1,3] or
            np.any(latest[:,3]<latest[:,2])):
        raise ValueError('pair not suitable')
    return int(idx)

def unit(rgb):
    arr=np.asarray(rgb,dtype=float)
    if arr.shape!=(54,96,3):raise ValueError('image dimensions')
    p=(arr-arr.mean(axis=(0,1))).ravel()
    mag=np.linalg.norm(p)
    if not np.isfinite(mag) or mag<1.e-6:raise ValueError('no texture')
    return p/mag


from math import atan2,degrees,radians,tan,cos,sin,hypot
from itertools import product
from s2r_lighting.scene import Room

GRADE=radians(2.25)
LIGHTS=(1.25,.75,1.75)
ORIGIN=(0,0,0.,0,0,0)


def mul(a,b):
    w,x,y,z=a;l,i,j,k=b
    return (w*l-x*i-y*j-z*k,w*i+x*l+y*k-z*j,w*j+y*l+z*i-x*k,w*k+z*l+x*j-y*i)


def pose(length,anchor,delta):
    # Nominal grade and ride height as in the offline preflight. World axes are metres.
    dx,dy,angle,h,p,r=delta
    x,y,yaw=anchor
    x+=dx*.001;y+=dy*.001
    yaw=(yaw+radians(angle))*.5
    v,u=cos(GRADE*.5),sin(GRADE*.5)
    q=(v*cos(yaw),u*sin(yaw),u*cos(yaw),v*sin(yaw))
    q=mul(q,(cos(radians(p)*.5),0.,sin(radians(p)*.5),0.))
    q=mul(q,(cos(radians(r)*.5),sin(radians(r)*.5),0.,0.))
    return np.array([x,y,.562+(length-x)*tan(GRADE)+.001*h,*q])


def xyh(q):
    x,y,_,a,b,c,d=q
    return float(x),float(y),atan2(2*(a*d+b*c),1-2*(c*c+d*d))


def distant(d,m):
    return hypot(d[0]-m[0],d[1]-m[1])>=40 or abs(d[2]-m[2])>=2


def choose(scored):
    order=sorted(scored,key=lambda d:(-scored[d],d))
    first=order[0]
    other=next(q for q in order if distant(q,first))
    return first,other


def search(scene,anchor,targets,power):
    """One map, one navigation target, one or more independent rear images."""
    room=Room(scene,power=power)
    length=scene['size'][0]
    T=np.stack([unit(x) for x in targets])
    cache={}
    def score(d):
        if d not in cache:
            image=room.frame(pose(length,anchor,d),1)
            cache[d]=T@unit(image)
        return cache[d]
    grid=[(x,y,z,0,0,0) for x,y,z in product(range(-100,101,20),range(-100,101,20),range(-5,6))]
    records=[]
    for i,_ in enumerate(targets):
        coarse,other=choose({d:score(d)[i] for d in grid})
        trial=[(*coarse[:3],h,p,r) for h,p,r in product(range(-20,21,10),range(-2,3),range(-2,3))]
        top=max(trial,key=lambda d:score(d)[i])
        neighbours=[]
        for a,b,c in product(range(-20,21,5),range(-20,21,5),range(-4,5)):
            x,y,z=top[0]+a,top[1]+b,top[2]+c*.25
            if abs(x)<=100 and abs(y)<=100 and abs(z)<=5:
                neighbours.append((x,y,z,*top[3:]))
        best=max(neighbours,key=lambda d:score(d)[i])
        records.append(dict(power=power,base_score=score(ORIGIN)[i],coarse_score=score(coarse)[i],
             other_score=score(other)[i],margin=score(coarse)[i]-score(other)[i],best_score=score(best)[i],
             coarse_dx=coarse[0],coarse_dy=coarse[1],coarse_yaw=coarse[2],
             alt_dx=other[0],alt_dy=other[1],alt_yaw=other[2],dx=best[0],dy=best[1],yaw=best[2],
             height=best[3],pitch=best[4],roll=best[5],fine_candidates=len(neighbours),
             boundary=int(abs(best[0])==100 or abs(best[1])==100 or abs(best[2])==5),
             nuisance_boundary=int(abs(best[3])==20 or abs(best[4])==2 or abs(best[5])==2)))
    return records
