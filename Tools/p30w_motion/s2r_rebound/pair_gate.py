from .pair import pulse, missing
from math import degrees, isfinite

def wrap(x):
    return (x+180)%360-180

def check(front,rear,reference):
    if not all(isfinite(a) for a in (front,rear,reference)):
        return False
    delta=wrap(front-rear)
    return abs(delta)<=.6+1e-10 and abs(wrap(rear+.5*delta-reference))<=1.5+1e-10

class Guard:
    def __init__(self,policy):
        if policy not in ('agreement','receipt','stamp'):
            raise ValueError('unknown policy')
        self.policy=policy
        self.tick=self.last=self.start=None
        self.open=False
        self.frame={}
        self.reason='cold'
    def fault(self,reason):
        self.open=False
        self.start=None
        self.reason=reason
    def step(self,t,vision,anchor):
        # Hold the vision sample until the packet for the same stamp arrives.
        if type(t)!=int or (self.tick is not None and t-self.tick!=20):
            raise ValueError('broken clock')
        self.tick=t
        self.frame.pop(t-120,None)
        if vision is not None:
            if len(vision)!=2 or not all(map(isfinite,vision)):
                self.fault('invalid')
                return
            self.frame[t]=vision
            if abs(wrap(vision[0]-vision[1]))>.6+1e-10:
                self.fault('camera')
                self.frame.clear()
                return
        if self.policy=='agreement':
            stamp=t
            arrived=vision is not None
        elif anchor is not None:
            if len(anchor)!=2 or type(anchor[0])!=int or anchor[0]!=t-100 or not isfinite(anchor[1]):
                self.fault('invalid')
                return
            stamp=anchor[0]
            arrived=True
            v=self.frame.get(t if self.policy=='receipt' else stamp)
            if v is None:
                self.fault('unpaired')
                return
            if not check(*v,anchor[1]):
                self.fault('heading')
                return
        else:
            stamp=None
            arrived=False
        if not arrived:
            if self.last is None or t-self.last>200:
                self.fault('expired')
            return
        if self.last is None or stamp-self.last!=100 or self.start is None:
            self.start=stamp
        self.last=stamp
        if stamp-self.start>=2000:
            self.open=True
        self.reason='allow' if self.open else 'pending'
