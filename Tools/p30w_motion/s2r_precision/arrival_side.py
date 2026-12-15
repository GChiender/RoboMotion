"""Offline yaw feedforward on a residual lateral error."""
import math

def bend(cmd,along,side,permit):
    if not permit:return [0.,0.,0.]
    if len(cmd)!=3 or not all(math.isfinite(v) for v in (*cmd,along,side)):
        raise ValueError('invalid estimate')
    u=list(cmd)
    if u[0]<=0. or not .024<along<.20 or abs(side)<=.010:return u
    taper=min(1.,(.20-along)/.05,(along-.024)/.031)
    bias=math.copysign(min(.14,8*(abs(side)-.010)),side)
    u[2]=min(.65,max(-.65,u[2]+taper*bias))
    return u
