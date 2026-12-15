"""Simulator-only payload injection and a causal, latching, veto-only observer."""
from collections import deque
from math import dist

CASES=('all_old','front_old','pair_old','expired_old','all_guard','front_guard','clean_guard','short_guard','short_old','total_old','total_guard','clean_old','pair_guard','expired_guard')

class Freeze:
    def __init__(self,mode):
        if mode not in {job.split('_')[0] for job in CASES}:raise ValueError('mode')
        self.mode=mode
        self.last={}

    def range_read(self,t,value):
        if self.mode=='total' and 8800<=t<14500:
            if 'range' not in self.last:raise ValueError('missing range donor')
            return self.last['range']
        if t%40==0:self.last['range']=value
        return value

    def active(self,name,t):
        return (8800<=t<(9300 if self.mode in ('short','expired') else 14500)
                and self.mode!='clean' and not (self.mode=='front' and name=='rear')
                and not (self.mode=='pair' and name=='depth'))

    def frame(self,name,t,x):
        if self.active(name,t):
            if name not in self.last:raise ValueError('missing donor')
            return self.last[name].copy()
        self.last[name]=x.copy()
        return x


class Gate:
    def __init__(self):
        self.path=deque(maxlen=11)
        self.views={'front':(-1,None,0),'depth':(-1,None,0)}
        self.latch=False

    def push(self,name,at,h):
        t,prior,n=self.views[name]
        if at<=t:return
        self.views[name]=(at,h,n+1 if prior==h else 1)

    def tick(self,t,serial,front,depth,xy):
        if front is not None:self.push('front',serial,front)
        for stamp,payload in depth:self.push('depth',stamp,payload)
        self.path.append((t,xy))
        old,p=self.path[0]
        if (t-old==200 and self.views['front'][2]>=3 and self.views['depth'][2]>=5
                and dist(xy,p)>.002):
            self.latch=True
        return self.latch
