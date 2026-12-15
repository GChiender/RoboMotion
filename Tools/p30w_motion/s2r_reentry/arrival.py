"""Replay an extra two seconds of outer approach without changing any original time."""
import numpy as np
from s2r_crossing.metrics import world as previous,spacing,yaw

def world(c,q,speed_ms):
    entry,old,zone,gap=previous(c,q,1648)
    if speed_ms==1648 or not c['target']:return entry,old,zone,gap
    if speed_ms!=3648:raise ValueError('duration')
    dt=.5*np.arange(len(q))-c['start']-c['at']
    ii=(dt>=-3648)&(dt<-1648)
    if not ii.any():return entry,old,zone,gap
    x,y,h=c['anchor']
    u=q[ii]
    lateral=c['side']*(-3.+.000625*(dt[ii]+3648))
    dx=x+c['distance']*np.cos(h)-np.sin(h)*lateral-u[:,0]
    dy=y+c['distance']*np.sin(h)+np.cos(h)*lateral-u[:,1]
    a=yaw(u)
    f=dx*np.cos(a)+dy*np.sin(a)
    l=dy*np.cos(a)-dx*np.sin(a)
    zone[ii]=(np.round(f,2)>=-.4)&(np.round(f,2)<=1.90)&(abs(np.round(l,2))<=.84)
    earliest=.5*int(np.flatnonzero(zone)[0]) if zone.any() else None
    extra=float(1000*spacing.gap(f,l).min())
    return earliest,old,zone,extra if gap is None else min(extra,gap)
