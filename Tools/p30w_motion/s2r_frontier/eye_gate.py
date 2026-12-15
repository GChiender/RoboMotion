"""Causal diagnostic labels for archived manual turns. No permission to move."""
from math import isfinite
from s2r_margin.timing import M
from s2r_margin.timing_intent import IntentGate


class Recovery(IntentGate):
    def __init__(self,link=True):
        super().__init__()
        self.deadline=-1
        self.link=link

    def clear(self,why):
        # Delivery silence immediately invalidates the current state. No frame is
        # extrapolated. Keep a quarantined history only for a late adjacent pair.
        self.waiting=None
        if why=='image_silent' and self.prev is not None and self.vision_since is not None:
            self.waiting=(self.prev,self.vision_since)
        super().clear(why)

    def pair(self,now,p):
        if max(p.arrived)>now:raise ValueError('undelivered')
        self.advance(now)
        origin=self.prev if self.waiting is None else self.waiting[0]
        if origin is not None and any(a==b for a,b in zip(origin.digest,p.digest)):
            self.clear('repeat')
            return
        if self.link and self.waiting is not None:
            old,since=self.waiting
            self.waiting=None
            if (all(b==a+1 for a,b in zip(old.seq,p.seq))
                    and all(0<b-a<=150*M for a,b in zip(old.arrived,p.arrived))
                    and all(0<b-a<=150*M for a,b in zip(old.stamp,p.stamp))
                    and all(a!=b for a,b in zip(old.digest,p.digest))):
                self.prev,self.vision_since=old,since
                # Parent rechecks validity, source age, synchronization, and rates.

        super().pair(now,p)
        if self.active and self.veto=='image_motion':
            avg=sum(p.rates)/2
            seen=self.turn.get(avg>0)
            if abs(avg)>=8 and seen is not None and 0<=self.stamp-seen<=350*M:
                self.deadline=now+2000*M

    def command(self,now,yaw):
        old=self.intent
        super().command(now,yaw)
        if (old is None or now-old[0]>80*M or not isfinite(yaw)
                or abs(yaw)>.01 and abs(old[1])<=.01):
            self.deadline=-1

    def label(self,now):
        return super().check(now)[0]

    def check(self,now):
        reason=self.label(now)
        if reason=='quiet' and now<=self.deadline:
            self.deadline=-1
            return reason,True
        return reason,False


class Guarded(Recovery):
    limits={'pad':(80*M,.01),'target':(20*M,0.),'state':(20*M,.15)}

    def __init__(self,link=True):
        super().__init__(link)
        self.votes={}

    def observe(self,now,key,value):
        if key not in self.limits:raise ValueError('unknown stream')
        self.advance(now)
        self.votes[key]=(now,value)

    def label(self,now):
        reason=super().label(now)
        if reason!='quiet':return reason
        for key,(age,bound) in self.limits.items():
            v=self.votes.get(key)
            if v is None or now-v[0]>age:return key+'_missing'
            if not isfinite(v[1]) or abs(v[1])>bound:return key+'_active'
        return reason


class Watched(Guarded):
    """Do not rely on a yaw stream that repeats exactly through a nominal timeout."""
    previous=None
    since=None

    def sample(self,now,stamp,w):
        super().sample(now,stamp,w)
        if not isfinite(w) or self.previous!=w:
            self.previous=w
            self.since=stamp
        elif stamp-self.since>=20*M:
            self.q=None
