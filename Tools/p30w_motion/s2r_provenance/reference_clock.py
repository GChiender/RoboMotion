"""Causal bounded clock transfer. Integer nanoseconds retain absolute epoch precision."""
from bisect import bisect_right

class Clock:
    def __init__(self,anchors,ppm):
        if type(ppm)!=int or not 0<=ppm<=10000:raise ValueError('clock_contract')
        self.ppm=ppm
        self.t,self.known,self.limits=[],[],[]
        for a,lo,hi,known in anchors:
            if not (all(type(v)==int for v in (a,lo,hi,known)) and lo<=hi<=known):
                raise ValueError('clock_contract')
            lower,upper=lo-a,hi-a
            if self.t:
                if a<=self.t[-1] or known<=self.known[-1]:raise ValueError('clock_order')
                radius=self.drift(a-self.t[-1])
                lower=max(lower,self.limits[-1][0]-radius)
                upper=min(upper,self.limits[-1][1]+radius)
                if lower>upper:raise ValueError('clock_conflict')
            self.t.append(a)
            self.known.append(known)
            self.limits.append((lower,upper))

    def drift(self,dt):
        return (dt*self.ppm+999999)//1_000_000

    def project(self,value,received):
        """Use only sync intervals known by receipt and already observed on the source."""
        i=min(bisect_right(self.known,received),bisect_right(self.t,value))-1
        if i<1:raise ValueError('clock_missing')
        dt=value-self.t[i]
        if dt>2_000_000_000 or self.t[i]-self.t[i-1]>2_000_000_000:
            raise ValueError('clock_gap')
        lo,hi=self.limits[i]
        middle=(lo+hi)//2
        return value+middle,hi-middle+self.drift(dt)
