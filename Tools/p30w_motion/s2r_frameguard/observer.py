"""Only delivered signatures and timestamped odometry enter this veto."""
from collections import deque
from math import hypot,isfinite

class Monitor:
    def __init__(self):
        self.lock=False
        self.window=deque(maxlen=3)
        self.last=(0,0,0,False)
    def add(self,serial,t,x,y,a,hashes):
        if not all(isfinite(k) for k in (x,y,a,t,serial)) or len(hashes)!=2:
            raise ValueError('malformed observation')
        if self.window:
            n,prior,*_=self.window[-1]
            if serial==n:return self.last
            if serial<n or t<=prior:raise ValueError('unordered')
            if serial!=n+1:self.window.clear()
        self.window.append((serial,t,x,y,a,hashes))
        same=move=0
        if len(self.window)==3:
            (_,start,u,v,r,base),mid,_=self.window
            span=(t-start)/1000.
            same=sum(1<<j for j in (0,1) if base[j]==mid[-1][j]==hashes[j])
            move=int(hypot(x-u,y-v)>.01*span or abs(a-r)>.05*span)
        event=same*move
        self.lock=self.lock or bool(event)
        self.last=(same,move,event,self.lock)
        return self.last
