"""Read-only reconstruction of the approach to the first surveyed waypoint."""
import math
import numpy as np


def local(pose,goal):
    """Positive along or side means the goal is ahead or left in the goal frame."""
    if len(pose)!=3 or len(goal)!=3 or not np.isfinite([pose,goal]).all():
        raise ValueError('nonfinite pose or goal')
    x,y,angle=np.subtract(goal,pose)
    c,s=math.cos(goal[2]),math.sin(goal[2])
    return 1000*(x*c+y*s),1000*(y*c-x*s),math.degrees(math.atan2(math.sin(angle),math.cos(angle)))


def arrival_frame(records,goal):
    matches=[i for i,r in enumerate(records) if r['goal']==goal]
    if len(matches)>1:raise ValueError('ambiguous first goal')
    return matches[0] if matches else None


def terminal(req,cmd,k):
    if not (0<=k<len(req) and req.shape==cmd.shape==(len(req),3) and np.isfinite([req,cmd]).all()):
        raise ValueError('invalid window')
    active,executing=[np.max(abs(v[:k+1]),axis=1)>1e-10 for v in (req,cmd)]
    if executing[-1] or active[-1] or not active.any() or not executing.any():
        raise ValueError('no terminal stop')
    off=int(np.flatnonzero(active)[-1]+1)
    zero=int(np.flatnonzero(executing)[-1]+1)
    if zero<off:raise ValueError('wrong stopping order')
    start=int(np.flatnonzero(np.r_[True,~active[:off]])[-1])
    return start,off,zero


def cause(position,pad,angle,angular):
    vals=(position,pad,angle,angular)
    if not np.isfinite(vals).all() or min(vals)<0:raise ValueError('invalid fit')
    flags=[]
    if position+pad>.08:flags.append('position' if position>.08 else 'position_pad')
    if angle+angular>5:flags.append('heading' if angle>5 else 'heading_pad')
    return '+'.join(flags) or 'ok'


def shadow(pose,goal,start,raw):
    """Independent replay at observed poses only. The returned velocity is never integrated."""
    if len(raw)!=3 or len(start)!=2 or not np.isfinite([*raw,*start]).all():
        raise ValueError('invalid input')
    a,b,_=local(pose,goal)
    if raw[0]<=0 or math.dist(start,goal[:2])>.4 or not 24<a<180 or abs(b)<=45 or raw[1]*b<0:
        return raw
    target=min(.115,.0026*abs(b))*min(1.,(a-24)/120)
    if target<=abs(raw[1]):return raw
    return [raw[0],math.copysign(target,b),raw[2]]


def project(command,yaw,h):
    """Project velocity requests into a path-normal displacement at 20 ms sampling."""
    if (command.shape!=(len(yaw),3) or yaw.shape!=(len(yaw),) or not np.isfinite(yaw).all()
             or not np.isfinite(command).all() or not math.isfinite(h)):
        raise ValueError('projection timeline')
    return float(20.*np.sum(command[:,0]*np.sin(yaw-h)+command[:,1]*np.cos(yaw-h)))


def section(history,goal,a,b,wanted):
    """First bracketed approach to a plane normal to the short goal, in millimetres."""
    if not (0<=a<b<len(history) and math.isfinite(wanted)):raise ValueError('invalid interval')
    along,side,_=local(history[a],goal)
    for i in range(a+1,b+1):
        newer,across,_=local(history[i],goal)
        if along>newer and along>=wanted>=newer:
            u=(along-wanted)/(along-newer)
            return 20*(i-1+u),side+u*(across-side)
        along,side=newer,across
    raise ValueError('no crossing in active segment')
