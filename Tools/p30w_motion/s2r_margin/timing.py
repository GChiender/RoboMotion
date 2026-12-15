"""Prefix angular-rate observations only. No output authorizes motion."""
from collections import deque
from dataclasses import dataclass
from math import isfinite, degrees
M=1_000_000


@dataclass(frozen=True,slots=True)
class Pair:
    seq:tuple
    stamp:tuple
    uncertainty:tuple
    arrived:tuple
    digest:tuple
    rates:tuple
    valid:bool=True


class Gate:
    """Process only the next sample or delivered pair, then poll at the scheduler clock."""
    def __init__(self):
        self.time=-1
        self.last=None
        self.clock=deque()
        self.q=None
        self.active=False
        self.turn={}
        self.clear('start')

    def clear(self,why):
        self.prev=None
        self.ready=None
        self.active=False
        self.vision_since=None
        self.veto=why
        self.turn.clear()

    def advance(self,now):
        if now<self.time:raise ValueError('out of order')
        self.time=now
        if self.last is not None and now-self.last>20*M:
            self.q=None
            self.clear('imu_silent')
        if self.ready is not None and now-self.ready>150*M:
            self.clear('image_silent')

    def sample(self,now,stamp,w):
        self.advance(now)
        if self.last is not None and not 0<stamp-self.stamp<=10*M:
            self.q=None
            self.clear('imu_sequence')
            if stamp<=self.stamp:
                return
        self.stamp=stamp
        self.last=now
        while self.clock and now-self.clock[0][0]>2000*M:self.clock.popleft()
        v=now-stamp
        while self.clock and self.clock[-1][1]>=v:self.clock.pop()
        self.clock.append((now,v))
        if not isfinite(w):
            self.q=None
            self.clear('imu_invalid')
            return
        if abs(w)>.05:
            self.q=None
            if abs(w)>.14:self.turn[w>0]=stamp
        elif self.q is None:self.q=stamp

    def status(self,now):
        self.advance(now)
        if self.last is None:return 'imu_missing'
        if now-self.last>20*M:return 'imu_silent'
        if now-self.stamp-self.clock[0][1]>20*M:return 'imu_pending'
        if self.prev is None:return self.veto
        if self.veto:return self.veto
        p=self.prev
        if self.stamp<max(p.stamp):return 'imu_behind'
        if now-self.clock[0][1]-min(p.stamp)+max(p.uncertainty)>250*M:return 'image_old'
        if self.q is None:return 'turning'
        if min(p.stamp)-self.q<500*M:return 'overlap'
        return 'quiet'

    def pair(self,now,p):
        self.advance(now)
        if max(p.arrived)>now:raise ValueError('undelivered')
        if p.seq[0]!=p.seq[1] or min(p.uncertainty)<0 or abs(p.stamp[0]-p.stamp[1])+sum(p.uncertainty)>10*M:
            self.clear('desync');return
        if now-min(p.arrived)>250*M or not p.valid:
            self.clear('invalid');return
        if self.last is None or now-self.last>20*M:
            self.clear('imu_silent');return
        if now-self.clock[0][1]-min(p.stamp)+max(p.uncertainty)>250*M:
            self.clear('image_old');return
        old=self.prev
        if old is not None:
            if any(a+1!=b for a,b in zip(old.seq,p.seq)) or any(
                 not 0<b-a<=150*M for a,b in zip(old.stamp,p.stamp)) or any(
                 a>=b for a,b in zip(old.arrived,p.arrived)):
                self.clear('sequence')
            elif any(a==b for a,b in zip(old.digest,p.digest)):
                self.clear('repeat')
        self.ready=now
        why=self.veto if self.prev is None else None
        self.prev=p
        if why:
            self.veto='warmup' if why=='start' else why
            return
        if not all(isfinite(x) for x in p.rates):
            self.clear('invalid');return
        a,b=(v*(z-y)/1e9 for v,z,y in zip(p.rates,p.stamp,old.stamp))
        if abs(a-b)>1:
            self.vision_since=None
            self.veto='disagree';return
        avg=sum(p.rates)*.5
        seen=self.turn.get(avg>0)
        if abs(avg)>=8 and seen is not None and 0<=self.stamp-seen<=350*M:
            self.active=True
        if max(map(abs,p.rates))>degrees(.05):
            self.vision_since=None
            self.veto='image_motion';return
        if self.vision_since is None:self.vision_since=old.stamp
        self.veto='short' if min(b-a for a,b in zip(self.vision_since,p.stamp))<500*M else ''

    def check(self,now):
        why=self.status(now)
        event=self.active and why=='quiet'
        if event:self.active=False
        return why,event
