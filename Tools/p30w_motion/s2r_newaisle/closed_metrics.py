"""Recreate 0.5 ms entry and bucket motion. Relative time is reported, never a command."""
import numpy as np


def measure(zone,active):
    if zone.shape!=(40*len(active)+1,):raise ValueError('clock')
    if not zone.any():return (None,0.,None)
    start=int(np.flatnonzero(zone)[0])
    overlap=.5*int(zone[:-1].reshape(-1,40)[active].sum())
    def lead(ms):
        history=np.flatnonzero(active[:ms])
        return start*.5-(int(history[-1])+1)*20 if len(history) else start*.5
    return lead((start+39)//40),overlap,lead(len(active))


def geometry(q,cfg):
    t=.5*np.arange(len(q))-cfg['reference']
    u=cfg['side']*np.where(t<-1648,-3+.000625*(t+3648),np.where(t<0,-.72+1.03*t/1648,(t-720)/1000))
    visible=(t>=-3648)&(t<1440)
    x,y,angle=cfg['anchor']
    dx=x+cfg['distance']*np.cos(angle)-u*np.sin(angle)-q[:,0]
    dy=y+cfg['distance']*np.sin(angle)+u*np.cos(angle)-q[:,1]
    w,a,b,d=q[:,3:7].T
    h=np.arctan2(2*(w*d+a*b),1-2*(b*b+d*d))
    f=dx*np.cos(h)+dy*np.sin(h)
    l=dy*np.cos(h)-dx*np.sin(h)
    inside=visible&(np.round(f,2)>=-.4)&(np.round(f,2)<=1.90)&(np.abs(np.round(l,2))<=.84)
    low=np.abs(f)-.497
    high=np.abs(l)-.308
    gap=(np.hypot(np.maximum(low,0),np.maximum(high,0))+np.minimum(0,np.maximum(low,high))-.14)
    return inside,1000*float(gap[visible].min())
