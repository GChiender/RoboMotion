"""Candidate veto using only delivered frames and measured position."""
from s2r_crossdepth.common import Gate
SITES=('K602','K603','K605','K609','K617','K619')
ARMS=('original','legacy','protected','healthy')

class PairGate(Gate):
    """In addition to the unchanged K632 detector, check long identical triple streams."""
    def __init__(self,rear):
        super().__init__()
        self.rear=rear
        self.views['rear']=(-1,None,0)

    def tick(self,t,serial,front,depth,xy):
        if front is not None and serial in self.rear:
            self.push('rear',serial,self.rear[serial])
        super().tick(t,serial,front,depth,xy)
        if (self.views['rear'][0]==serial and self.views['rear'][2]>=6 and
            self.views['front'][0]==serial and self.views['front'][2]>=6 and
            self.views['depth'][2]>=10):
            self.latch=True
        return self.latch
