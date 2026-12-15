"""Additional veto while a continuous clearance interval is pending."""
from collections import deque
import math

class Pending:
    def __init__(self,digits):
        if type(digits)!=int or not 0<=digits<=6:raise ValueError('precision')
        self.digits=digits
        self.buffer=deque(maxlen=101)
        self.last=self.fault=None
        self.checked=False

    def step(self,t,xy,blocked,since):
        if self.fault:return self.fault
        self.checked=False
        if type(t)!=int or (self.last is not None and t!=self.last+20):self.fault='gap'
        elif len(xy)!=2 or not all(math.isfinite(v) for v in xy):self.fault='invalid'
        else:
            self.last=t
            self.buffer.append(tuple(round(float(v),self.digits) for v in xy))
            if blocked and since is not None and t-since>=2000:
                self.checked=True
                if len(self.buffer)!=101:self.fault='history'
                elif len(set(self.buffer))==1:self.fault='constant'
        return self.fault
