"""Act on the observed approach prior to stopping. Offline simulation only."""
from math import hypot, sin, cos, copysign, isfinite

def adjust(mode,cmd,along,side,terminal):
    if mode not in ('base','cap','yaw','mix') or len(cmd)!=3 or not all(isfinite(t) for t in (*cmd,along,side)):
        raise ValueError('input')
    if mode=='base' or not terminal or cmd[0]<=0 or not 0<along<.18 or abs(side)<=.014:return cmd
    w=min(1.,(.18-along)/.06)*min(1.,(abs(side)-.014)/.005)
    u=list(cmd)
    if mode in ('cap','mix'):u[0]-=w*max(0.,u[0]-.1)
    if mode in ('yaw','mix'):u[2]=max(-.65,min(.65,u[2]+copysign(.12*w,side)))
    return u


def solve(mode,q,goal,h,goals,raw):
    dx,dy=goal[0]-q[0],goal[1]-q[1]
    along=dx*cos(h)+dy*sin(h)
    side=dy*cos(h)-dx*sin(h)
    terminal=any(hypot(goal[0]-x,goal[1]-y)<1e-8 for x,y in goals)
    return adjust(mode,raw,along,side,terminal)
