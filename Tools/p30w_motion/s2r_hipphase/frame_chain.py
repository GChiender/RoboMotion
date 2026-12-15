"""Replay one ordered stream of packet receipts, board frames and map events.

Use a single simulated receiver. No handoff can outlive a veto, even a veto
on a tick at which no status update would otherwise have been examined.
"""
from bisect import bisect_right
from typing import NamedTuple
from s2r_rebound.clock import Slot
from s2r_rebound.pair_gate import check
from .frame_delay import M,require

class Packet(NamedTuple):
    stamp:int               # assigned simulated capture time, ms
    arrival:int             # latest of four required arrivals, ns on simulation axis
    rear:float              # signed gyro vs camera yaw residual
    front:float

class Clock:
    """Track a 2s run of contiguous, bracketed yaw checks at 100ms spacing."""
    def __init__(self):
        self.now=self.since=self.last=None
        self.valid=False
        self.reason='cold'
        self.longest=0

    def step(self,t,p):
        require(type(t) is int and t>=0 and (self.now is None or t==self.now+20),'clock')
        self.now=t
        if p is not None:
            require(type(p.stamp) is int and type(p.arrival) is int and
                    0<=p.stamp*M<=p.arrival<=t*M,'future')
            ordered=self.last is None or p.stamp>self.last
            continuous=self.last is not None and p.stamp==self.last+100
            if ordered:self.last=p.stamp
            if not ordered or t-p.stamp>200 or not check(p.front,p.rear,0.):
                self.valid=False
                self.since=None
                self.reason='order' if not ordered else 'expired' if t-p.stamp>200 else 'heading'
            else:
                if not continuous or self.since is None:self.since=p.stamp
                self.longest=max(self.longest,p.stamp-self.since)
                self.valid=p.stamp-self.since>=2000
                self.reason='ok' if self.valid else 'warmup'
        elif self.last is None or t-self.last>200:
            self.valid=False
            self.since=None
            self.reason='expired'

class Channel:
    """Queued events are not observations until their own receive tick."""
    def __init__(self,first,packets,changes,end):
        self.now=first-20
        self.clock=Clock()
        self.queue=sorted((p for p in packets if p.arrival>self.now*M),key=lambda x:x.arrival)
        self.pos=0
        self.changes=changes
        self.end=end

    def snap(self,t):
        require(t<=self.now,'future map')
        stamp=t if self.end is None else min(t,self.end)
        version=bisect_right(self.changes,stamp)
        return stamp,version,version==1

    def step(self):
        self.now+=20
        t=self.now
        p=None
        if self.pos<len(self.queue) and self.queue[self.pos].arrival<=t*M:
            p=self.queue[self.pos]
            self.pos+=1
            require(self.pos==len(self.queue) or self.queue[self.pos].arrival>t*M,'multiple receipts')
        self.clock.step(t,p)
        return p

    def follow(self,slot,events):
        count=0
        valid=self.clock.valid
        for e in events:
            due=e['ms']
            require(due>=self.now and (due-self.now)%20==0,'status time')
            while self.now<due:
                self.step()
                if not self.clock.valid:
                    valid=False
                    slot.cancel()
            count+=int(slot.follow(due,*self.snap(due),e,localized=valid))
        return count

def review(job,start,caps,packets,changes,end,lag,link,*,channel=None):
    c=channel or Channel(start-2400,packets,changes,end)
    require(c.now<start and (start-c.now)%20==0,'review time')
    s=Slot(job,start)
    used=[]
    captures=[]
    arrivals=[]
    delays=[]
    reason=''
    held=False
    while c.now<start+600:
        p=c.step()
        now=c.now
        if now<start:continue
        if not c.clock.valid:
            held=True
            reason=reason or c.clock.reason
        if p is not None and 0<=p.stamp-start<=200:
            r=caps[(p.stamp-start)//100]
            require(p.stamp==r['ms'],'capture')
            used.append(now-start)
            captures.append(p.stamp-start)
            arrivals.append(p.arrival-start*M)
            delays.append(p.arrival-(p.stamp+100)*M)
            result=s.frame(now,p.stamp,r['version'],r['reading'])
            if result['reason']!='observing':reason=reason or result['reason']
        if now==start+400:
            result=s.prepare(now,*c.snap(now-lag))
            if result['reason']!='proposed':reason=reason or result['reason']
    reply=start+400+link
    result=s.commit((job,start),reply if reply<=c.now else None,c.now,*c.snap(c.now),localized=not held)
    return dict(decision=result['decision'],reason=reason or result['reason'],
                captures_ms=','.join(map(str,captures)),arrivals_ns=','.join(map(str,arrivals)),
                used_ms=','.join(map(str,used)),frames=len(used),early100=sum(x>0 for x in delays),
                extra_ms=sum(max(0,t-(i+1)*100) for i,t in enumerate(used)) if len(used)==3 else -1,
                local=int(not held),longest_ms=c.clock.longest),s
