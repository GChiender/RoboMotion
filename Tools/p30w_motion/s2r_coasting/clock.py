"""Shadow comparison of continuation of an already authorized action. No actuators."""
from s2r_rgb.inputs import MS,require

STEP=20*MS
TTL=250*MS


class Lease:
    """0 denied, 1 newly consumed evidence, 2 same receipt still covers the next tick."""
    def __init__(self,strict=False):
        self.strict=strict
        self.last=None
        self.seq=None
        self.source=None
        self.ready=None
        self.expires=None
        self.latched=False
        self.active=False
        self.receipts=self.joins=0

    def sample(self,t,batch,*,alarm=False,fault=False,proof=True,connected=True,new_trial=False):
        require(self.last is None or t>self.last,'nonmonotonic decision clock')
        time_gap=self.last is not None and t-self.last!=STEP
        self.last=t
        # Independent local challenges are assumed active at a new input only.
        # The continuous run never requests new_trial.
        if new_trial and batch and self.latched:
            self.latched=False
            self.active=False
        bad=(time_gap or alarm is not False or fault is not False or
             proof is not True or connected is not True)
        received=False
        for seq,arrival,source,expiry,sync,blocked in batch:
            require(arrival<=t,'future delivery')
            valid=(sync is True and blocked is False and source<=arrival<=t<=expiry<=source+TTL
                   and (self.seq is None or (seq==self.seq+1 and source>self.source and
                                              0<arrival-self.ready<=TTL)))
            if self.seq is None or seq>self.seq:
                self.seq,self.source,self.ready,self.expires=seq,source,arrival,expiry
                self.receipts+=1
                received=True
            if not valid:bad=True
        if not received and self.strict:bad=True
        if self.expires is None or t+STEP>self.expires:bad=True
        if bad:self.latched=True
        if self.latched:
            self.active=False
            return 0
        if received:
            self.joins+=int(self.active)
            self.active=True
            return 1
        if not self.active:return 0
        return 2
