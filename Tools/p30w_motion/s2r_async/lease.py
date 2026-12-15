"""Bounded asynchronous evidence for the isolated simulator. Never commands hardware."""
MS=1_000_000
STEP=20*MS
TTL=250*MS


class Fresh:
    """A row contains index, oldest timestamp, delivery time, margin, both flags, link status.
    Alerts are positive-only, delivered before (or with) the full pair.
    A 20 ms callback cannot modify the stamp, ID or lifetime of a camera sample.
    """
    def __init__(self):
        self.last=None
        self.current=None
        self.fault=None
        self.count=0
        self.pending={}

    def trip(self,cause):
        self.fault=self.fault or cause

    def tick(self,t,full=(),alerts=(),faults=(),clear=True):
        if type(t)!=int: raise ValueError('time')
        if self.last is not None and t-self.last!=STEP:self.trip('tick_gap')
        self.last=t
        for error in faults:self.trip(error or 'telemetry')
        alarm=unknown=blocked=False
        for seq,who in alerts:
            if type(seq)!=int or type(who)!=bool or (self.current and seq<=self.current[0]):
                self.trip('alert_order')
            self.pending[seq]=self.pending.get(seq,False) or who
            blocked=True
            alarm|=who
        for row in full:
            seq,stamp,ready,margin,flags,linked=row
            if not all(type(v)==int for v in row[:4]) or seq<0 or not stamp<=ready<=t or margin<0:
                self.trip('clock')
                continue
            if self.current:
                old,prior,at,guard,*_=self.current
                if seq!=old+1 or stamp<=prior or ready<=at:self.trip('sequence')
                if ready-prior+guard>TTL:self.trip('image_gap')
            if linked is not True:self.trip('links')
            if len(flags)!=2 or not all(type(v)==int and v in (0,1,2) for v in flags):
                self.trip('paired')
                continue
            if t-stamp+margin>TTL:self.trip('expired')
            self.pending.pop(seq,None)
            unknown|=2 in flags
            alarm|=1 in flags
            blocked|=any(flags)
            self.count=0 if blocked or self.pending else self.count+1
            self.current=row
        alarm|=any(self.pending.values())
        blocked|=bool(self.pending)
        age=serial=None
        flags=(-1,-1)
        if self.current is not None:
            serial,stamp,_,guard,flags,_=self.current
            age=t-stamp+guard
            if age+STEP>TTL:self.trip('image_deadline')
            alarm|=1 in flags
            unknown|=2 in flags
            blocked|=any(flags)
        if blocked or clear is not True or self.fault:self.count=0
        return dict(serial=serial,new=bool(full),age=age,pair=flags,alarm=alarm,unknown=unknown,
                    fault=self.fault,valid=bool(self.count>=3 and not blocked and not self.fault),
                    streak=self.count,early=bool(alerts))
