"""Strict virtual 50 Hz, 2-camera output. One explicit pair per motor tick. No transport."""
import heapq

STEP=20
TTL=250
SKEW=4


class PairBus:
    def __init__(self,delay=80):
        if type(delay)!=int or delay<0 or delay%STEP or delay+SKEW+STEP>TTL:raise ValueError('deadline')
        self.delay=delay
        self.queue=[]
        self.pending={}
        self.fault=None
        self.next=0
        self.arrived=0

    def push(self,serial,cam,stamp,ready,flag):
        # No consumers observe queued data before the receiving timestamp.
        heapq.heappush(self.queue,(ready,serial,cam,stamp,flag))

    def tick(self,now):
        if type(now)!=int or now!=self.next*STEP+self.delay:self.fault=self.fault or 'clock'
        received=[]
        while self.queue and self.queue[0][0]<=now:
            ready,i,c,stamp,f=heapq.heappop(self.queue)
            received.append((ready,i,c,stamp,f))
            self.arrived+=1
            if not all(type(x)==int for x in (ready,i,c,stamp,f)) or c not in (0,1) or i<0 or not (
                    i*STEP-c*SKEW==stamp<=ready<=stamp+TTL) or f not in (0,1,2):
                self.fault=self.fault or 'malformed'
            if i<self.next or (i,c) in self.pending:self.fault=self.fault or 'duplicate'
            self.pending[i,c]=f
        i=self.next
        self.next+=1
        if (i,0) not in self.pending or (i,1) not in self.pending:self.fault=self.fault or 'pair_missing'
        # Pending alarms suppress subsequent output until their own exposure has been consumed.
        danger=1 in self.pending.values()
        unknown=2 in self.pending.values()
        pair=[self.pending.pop((i,c),-1) for c in (0,1)]
        return dict(serial=i,block=bool(self.fault or danger or unknown),alarm=danger,unknown=unknown,
                    fault=self.fault,pair=pair,early=any(r[-1] and r[1]>i for r in received),
                    received=received,age_ms=now-i*STEP+SKEW)
