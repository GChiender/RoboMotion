"""Offline Boolean evidence only. A valid result does not certify clearance."""
from s2r_rgb.inputs import MS,require


class Gate:
    def __init__(self):
        self.now=-1
        self.last=-1
        self.seq=-1
        self.cutoff=-1
        self.source=-1
        self.online=True
        self.sampled=None
        self.break_chain()

    def break_chain(self):
        self.expires=-1
        self.clear_since=None
        self.alarm=True

    def advance(self,t):
        require(type(t) is int and t>=max(0,self.now),'noncausal time')
        self.now=t
        if t>self.expires:self.break_chain()

    def lose(self,t):
        self.advance(t)
        self.online=False
        self.break_chain()

    def up(self,t):
        self.advance(t)
        self.cutoff=t
        self.online=True
        self.break_chain()

    def observe(self,t,seq,source,expires,quality,alarm):
        self.advance(t)
        contiguous=(seq==self.seq+1 and (self.last<0 or 0<t-self.last<=250*MS))
        self.seq=max(self.seq,seq)
        self.last=t
        if not (self.online and contiguous and self.source<source and self.cutoff<=source<=t<=expires<=source+250*MS
                and quality is True and type(alarm) is bool):
            self.break_chain()
            return False
        self.source=source
        self.expires=expires
        self.alarm=alarm
        if alarm:self.clear_since=None
        return True

    def drop(self,t):
        self.advance(t)
        self.break_chain()

    def sample(self,t,independent_clear=False):
        self.advance(t)
        if self.sampled is not None and t-self.sampled>20*MS:self.clear_since=None
        self.sampled=t
        fresh=self.online and self.expires>=t
        if not fresh or self.alarm or independent_clear is not True:self.clear_since=None
        elif self.clear_since is None:self.clear_since=t
        return fresh, self.clear_since is not None and t-self.clear_since>=2000*MS


def challenge():
    """A synthetic positive control makes the denial check non-vacuous."""
    tests=[]
    for case in ('offline','silent','one_side','imu','command','feedback','late','repeated','jump',
                 'alarm','missing_clear','stale_after_reconnect','unknown_alarm','future','too_long'):
        for phase in range(20):
            g=Gate()
            before=denied=recover=accepted=None
            # All three values are synthetic: image, independent clear and link condition.
            for k in range(0,6200,20):
                t=k*MS
                if case in ('offline','stale_after_reconnect'):
                    if k==2700:g.lose(t)
                    if k==3300:g.up(t)
                if k>=100 and k%100==0:
                    fault=2700<=k<3300
                    q=(case not in ('one_side','imu','command','feedback') or not fault)
                    muted=case=='silent' and fault
                    seq=k//100-1
                    if fault and case=='repeated':seq=25
                    if fault and case=='jump':seq+=1
                    source=t-100*MS
                    expiry=t+150*MS
                    if fault and case=='late':source,expiry=t-251*MS,t-MS
                    if fault and case=='future':source=t+MS
                    if fault and case=='too_long':expiry+=MS
                    if case=='stale_after_reconnect' and k==3400:source,expiry=t-180*MS,t+70*MS
                    if not muted:g.observe(t,seq,source,expiry,q,
                                            None if case=='unknown_alarm' and fault else case=='alarm' and fault)
                at=t+phase*MS
                fresh,permit=g.sample(at,not(case=='missing_clear' and 2700<=k<3300))
                if k==2680:before=permit
                if k>=2700 and not permit and denied is None:denied=at
                if k>=2700 and case!='silent' and k<3300:require(not permit,'permitted during fault')
                if case in ('offline','stale_after_reconnect') and 2700<=k<=3300:
                    require(not fresh,'disconnected or replayed pre-reconnect sample')
                if case=='stale_after_reconnect' and k==3400:require(not fresh,'old source')
                if case=='silent' and 2750<at/MS<3300:require(not fresh,'expired evidence')
                if k>=3300 and fresh and recover is None:recover=at
                if denied and permit and accepted is None:accepted=at
            require(before and denied and recover and accepted and accepted-recover>=2000*MS,'recovery')
            tests.append(dict(case=case,phase=phase,precondition=int(before),first_deny_ms=denied//MS,
                              evidence_ms=recover//MS,requalified_ms=accepted//MS,unsafe=0))
    return tests
