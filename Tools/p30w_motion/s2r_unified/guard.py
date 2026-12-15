"""Added veto on delivered same-side content, independent of routing and truth."""
from s2r_frameguard.observer import Monitor
from .real import period

class Evidence:
    def __init__(self):
        self.movement=Monitor()
        self.recent=[]
        self.raw=self.moving=self.alarm=0
        self.periods=(0,0)
        self.last=None

    def put(self,n,t,x,y,a,h,armed):
        item=(n,t,x,y,a,tuple(h))
        if self.last and n==self.last[0]:
            if item!=self.last:raise ValueError('same serial with changed payload')
            return
        self.raw,self.moving,trigger,_=self.movement.add(*item)
        if self.last and n!=self.last[0]+1:self.recent=[]
        self.last=item
        self.recent=(self.recent+[item[-1]])[-6:]
        self.periods=tuple(period(column) for column in zip(*self.recent))
        cycle=sum(1<<j for j,p in enumerate(self.periods) if p)
        if not self.alarm:self.alarm=trigger | (cycle if armed else 0)

    def reject(self):
        return bool(self.alarm or self.raw or any(self.periods) or len(self.recent)<6)
