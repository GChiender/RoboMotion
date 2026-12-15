"""Opening sensitivity under causal pure-turn requests; no event ID or time input."""
import numpy as np
from s2r_unseen.cadence_math import LEFT, RIGHT

ARMS=('cap','negative','cap_rev10','cap_rev30','rev10','rev30','cap_all10','cap_all30')


def schedule(walk,cmd,arm):
    if (arm not in ARMS or walk.ndim!=1 or walk.dtype.kind!='b' or len(walk)==0
            or cmd.shape!=(len(walk),3) or not np.isfinite(cmd).all()):
        raise ValueError('invalid experiment')
    active=arm.startswith('cap') or arm=='negative'
    gap=1 if arm.endswith('10') else 3 if arm.endswith('30') else 0
    fire=np.zeros(len(walk),bool)
    previous=0
    first=0
    for k,(x,y,z) in enumerate(cmd):
        pure=x==y==0 and z!=0
        if not k or walk[k]!=walk[k-1]:
            first=0
            if walk[k]:
                sign=int(np.sign(z)) if pure else 0
                if sign and ('all' in arm or sign*previous==-1):
                    first=gap
                previous=sign
            fire[k]=True
            debt=0.
            last=k
            continue
        if first:
            if k-last>=first:
                fire[k]=True
                last=k
                first=0
            continue
        if active and walk[k] and pure and abs(z)>=.95:
            loss=max(0.,LEFT if z>0 else RIGHT)/2
            debt+=1+loss if arm=='negative' else 1-loss
        else:
            debt=k-last
        if debt>=1.5:
            fire[k]=True
            last=k
            debt-=2
    return fire


def estimate(x,floor):
    if x.shape!=(50,) or not np.isfinite(x).all() or not floor>0:
        raise ValueError('consecutive second required')
    y=x-x.mean()
    c=np.fft.rfft(y)[2]/25
    amplitude=abs(c)
    total=np.mean(y*y)
    portion=amplitude**2/(2*total) if total>0 else 0.
    angle=np.angle(c)/(2*np.pi) if amplitude>=floor and portion>=.35 else None
    return angle,amplitude,portion
