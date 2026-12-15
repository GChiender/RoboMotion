"""Map-frame cross-check. Both inputs are time-tagged measurements."""
from math import dist,radians,atan2,sin,cos
from math import isfinite
class Compare:
    def __init__(self):
        self.last=None
        self.reason=''
    def fault(self,t,local,msg):
        if msg is None:
            if self.last is None or t-self.last>200:self.reason='expired'
        elif (len(msg)!=4 or not local or len(local)!=3 or type(msg[0])!=int or msg[0]!=t-100 or
            (self.last is not None and msg[0]<=self.last) or not all(isfinite(x) for x in (*local,*msg))):
            self.reason='invalid'
        else:
            self.last=msg[0]
            diff=local[2]-msg[3]
            if dist(local[:2],msg[1:3])>.04:self.reason='position'
            elif abs(atan2(sin(diff),cos(diff)))>radians(1.5):self.reason='heading'
            else:self.reason=''
        return self.reason
