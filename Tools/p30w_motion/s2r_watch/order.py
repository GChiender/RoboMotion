"""Additional consistency check for the 10 Hz virtual cameras and ordered range stream."""
from .stage import Gate


class OrderedGate(Gate):
    def __init__(self,*args):
        super().__init__(*args)
        self.stamp=None
        self.depth=None

    def sample(self,t,**data):
        if self.phase=='review':return False
        old=self.image
        first=self.release
        decision=super().sample(t,**data)
        if self.phase=='review':return False
        stamp=t-data['age_ms']
        delta=data['serial']-old
        if self.stamp is not None and (
                data['range_ms']<self.depth or delta not in (0,1)
                or abs(stamp-self.stamp-100*delta)>(1e-6 if not delta else 1.)):
            self.phase='review'
            self.release=first
            return False
        self.stamp=stamp
        self.depth=data['range_ms']
        return decision
