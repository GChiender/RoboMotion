"""Extra inhibition outside a retained near-field interlock, simulation only."""
from s2r_crossing.interlock import Receiver

class Forecast:
    def __init__(self,site):
        self.rx=Receiver(site,duplicate=False)
        self.phase='free'
        self.since=self.last=None
        self.near=False
    def advance(self,t,messages,inner):
        far=not self.rx.step(t,messages)
        self.last=t
        self.near=inner
        if self.rx.fault or type(inner)!=bool or self.phase=='review':
            self.phase='review'
        elif self.phase=='free' and far:
            self.phase='watch'
            self.since=t
        if self.phase=='watch':
            if t-self.since>=3500:self.phase='review'
            elif inner:self.phase='held'
        return self.phase!='review'
    def permit(self,t,resumed):
        if type(t)!=int or t!=self.last or type(resumed)!=bool:
            self.phase='review'
        if self.phase=='held' and resumed and not self.near and not self.rx.busy:
            self.phase='free'
            self.since=None
        return self.phase=='free'
