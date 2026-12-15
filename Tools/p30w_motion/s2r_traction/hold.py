"""Causal local stop evidence. Only observations enter the state machine."""
from collections import deque
from math import hypot,isfinite


class Monitor:
    def __init__(self,continuous=True):
        self.continuous=continuous
        self.prev=self.last=self.first=self.good_since=self.since=None
        self.stop=False
        self.blocked=False
        self.fault=None
        self.peak=self.spin=0.
        self.buffer=deque(maxlen=25)
        self.resets=[]
        self.cleared=False
        self.clearance=False
        self.eligible_before=False
        self.block_at=None

    def trip(self,cause):
        self.fault=self.fault or cause
        self.stop=False
        self.since=self.good_since=None
        self.clearance=False

    def watch(self,t):
        if self.last is None or t-self.last>=20 or t<self.last:self.trip('missing_sample')

    def observe(self,t,xy,gz,at,gyro_at):
        if self.fault:return
        if not all(type(x) is int for x in (t,at,gyro_at)) or at!=t or gyro_at!=t-5:
            self.trip('stale_or_wrong_clock');return
        if self.last is not None and t-self.last!=20:
            self.trip('missing_or_reordered');return
        if xy is None or len(xy)!=2 or not all(isfinite(x) for x in (*xy,gz)):
            self.trip('invalid_packet');return
        if self.prev is not None:
            v=hypot(xy[0]-self.prev[0],xy[1]-self.prev[1])*50
            self.buffer.append((v,abs(gz)))
            self.peak=max(x[0] for x in self.buffer)
            self.spin=max(x[1] for x in self.buffer)
        self.last=t
        self.prev=tuple(xy)
        was=self.stop
        self.stop=len(self.buffer)==25 and self.peak<=.01 and self.spin<=.05
        if not self.stop:
            if was and self.blocked:
                self.resets.append((t,self.since,self.peak,self.spin))
            self.good_since=None
            if self.continuous:
                self.since=None
                self.clearance=False
        elif not was:self.good_since=t

    def cross(self,t,hazard,clear):
        self.watch(t)
        if hazard:
            if not self.blocked:self.block_at=t
            self.blocked=True
            self.since=None
        if self.blocked and self.stop and self.first is None:self.first=t
        self.clearance=bool(not self.fault and clear and not hazard and (self.stop or not self.continuous))
        if self.blocked:
            if not self.clearance:self.since=None
            elif self.since is None:self.since=t
            if t-self.block_at>=8000:self.trip('hold_timeout')

    def releasable(self,t):
        return bool(self.blocked and self.stop and not self.fault and self.since is not None
                    and t-self.since>=2000 and t==self.last)

    def resumed(self,t):
        if not self.releasable(t):
            self.trip('unqualified_release')
            return False
        self.blocked=False
        self.cleared=True
        return True


class Adapter:
    """Pause only the local simulation's pending handoff. No reconcile or restart of a REVIEW."""
    def __init__(self,dispatch):
        self.graph=dispatch._graph
        self.key=self.graph.key
        self.operator=None
        self.bad=None
        dispatch._graph=self
        self.paused=False
        self.pending=None
        self.at=None
        self.review=False

    def step(self,tick):
        if self.operator:tick['operator']=self.operator
        receipt=tick.get('feedback')
        if self.bad and receipt:
            if self.bad=='wrong_id':receipt['action_id']='unmatched-action'
            if self.bad=='bad_arrival':receipt['error_m']=.081
            self.bad=None
        return self.graph.step(tick)

    def before(self,t,m):
        self.operator=None
        if self.review or m.fault:return
        if self.pending is not None and m.continuous:
            if t-self.pending>=3000:
                m.trip('handoff_timeout')
            elif not m.stop or (self.paused and t-m.good_since<200):
                self.operator='pause'
                self.paused=True
            elif self.paused:
                self.operator='resume'
                self.paused=False

    def after(self,t,r):
        status=r['status']
        if status=='STEP_DONE':self.pending=t
        if status=='ACCEPTED':self.pending=None
        if status=='REVIEW':self.review=True

    def close(self):
        self.graph.close()
