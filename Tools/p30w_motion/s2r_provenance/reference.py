"""Independent translation evidence only. No device access or command capability.

All times are integer nanoseconds on the host monotonic axis after clock transfer.
A successful check never proves source identity, content or freedom to move.
"""
AGE=150_000_000
ERROR=4_000_000

class Source:
    """A single source epoch. A fault requires a new independently established session."""
    def __init__(self,max_age_ns=AGE,max_error_ns=ERROR):
        if type(max_age_ns)!=int or type(max_error_ns)!=int or not 0<=max_error_ns<max_age_ns:
            raise ValueError('invalid time limits')
        self.age=max_age_ns
        self.error=max_error_ns
        self.last=self.fault=self.now=None

    def _fault(self,reason):
        self.fault=reason
        return reason

    def step(self,now_ns,seq,sample_ns,generated_ns,received_ns,uncertainty_ns):
        """One packet delivered. Repeated dispatch of the same estimate is not a new update."""
        if self.fault:return self.fault
        if (any(type(x)!=int for x in (now_ns,seq,sample_ns,generated_ns,received_ns,uncertainty_ns))
                or min(seq,uncertainty_ns)<0):return self._fault('bad_clock')
        if self.now is not None and now_ns<self.now:return self._fault('host_backwards')
        if uncertainty_ns>self.error:return self._fault('clock_uncertain')
        if not (sample_ns<=generated_ns and generated_ns+uncertainty_ns<=received_ns<=now_ns):
            return self._fault('causality')
        if self.last is not None:
            old,t,g,r,_=self.last
            if seq==old:return self._fault('duplicate_seq')
            if seq!=old+1:return self._fault('seq_gap')
            if t>=sample_ns:return self._fault('frozen_sample')
            if g>=generated_ns:return self._fault('frozen_generation')
            if r>=received_ns:return self._fault('reordered_receipt')
            if sample_ns-t>self.age:return self._fault('source_gap')
            if received_ns-r>self.age:return self._fault('receipt_gap')
        self.last=(seq,sample_ns,generated_ns,received_ns,uncertainty_ns)
        return self.tick(now_ns)

    def tick(self,now_ns):
        """Call at every consumer decision, even in silence. No packet refresh is implied."""
        if self.fault:return self.fault
        if type(now_ns)!=int:return self._fault('bad_clock')
        if self.now is not None and now_ns<self.now:return self._fault('host_backwards')
        self.now=now_ns
        if self.last is None:return self._fault('no_sample')
        _,sample,_,_,error=self.last
        if now_ns-sample+error>self.age:return self._fault('stale')
        return None
