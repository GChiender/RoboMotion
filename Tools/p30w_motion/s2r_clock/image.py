"""Optical displacement matched to an exactly integrated, piecewise-linear body gyro trace."""
import numpy as np

MS=1_000_000
GRID=np.arange(-150,151,dtype=np.int64)
EDGES=('left_start','left_stop','right_start','right_stop')


class Gyro:
    """Absolute integer time in ns. The rate may be supplied in rad/s or deg/s."""
    def __init__(self,ns,rate):
        self.t=np.asarray(ns,dtype=np.int64)
        self.w=np.asarray(rate,dtype=float)
        step=np.diff(self.t)
        if (len(self.t)<2 or self.t.shape!=self.w.shape or not np.all(np.isfinite(self.w))
             or np.any(step<=0) or np.any(step>6*MS)):
            raise ValueError('bad gyro clock or rate')
        self.m=np.diff(self.w)/(step*1e-9)
        self.total=np.r_[0.,np.cumsum((self.w[1:]+self.w[:-1])*.5*step*1e-9)]

    def at(self,ns,mode='phase'):
        q=np.asarray(ns,dtype=np.int64)
        if np.any(q<self.t[0]) or np.any(q>self.t[-1]):raise ValueError('outside gyro coverage')
        i=np.minimum(len(self.t)-2,np.searchsorted(self.t,q,'right')-1)
        u=(q-self.t[i])*1e-9
        if mode=='rate':return self.w[i]+u*self.m[i]
        return self.total[i]+u*(self.w[i]+.5*u*self.m[i])

    def integrate(self,start,end):
        if np.any(np.asarray(start)>=np.asarray(end)):raise ValueError('interval order')
        return self.at(end)-self.at(start)


def predictions(gyro,start,end):
    delta=GRID[:,None]*MS
    return gyro.integrate(start+delta,end+delta)


def arg(loss):
    score=np.sqrt(np.mean(loss,axis=1))
    if not np.isfinite(score).all() or np.ptp(score)<1e-10:return None
    return int(GRID[np.argmin(score)])


def group(i,edges):
    mid=i-.5
    dist=np.abs(np.asarray(edges)-mid)
    if dist.min()<=7:return EDGES[int(dist.argmin())]
    if edges[0]<mid<edges[1]:return 'left_body'
    if edges[2]<mid<edges[3]:return 'right_body'
    if edges[1]<mid<edges[2]:return 'between'
    return 'outside'


def regions(labels):
    mask=np.asarray(labels)
    edge=np.isin(mask,EDGES)
    body=np.isin(mask,['left_body','right_body'])
    return dict(edge=edge,body=body,all=np.ones(len(labels),bool),
           **{k:mask==k for k in dict.fromkeys(labels)})
