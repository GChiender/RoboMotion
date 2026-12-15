"""Simulated camera delivery to the revision gate on the 20 ms plant clock."""
from s2r_mapshift.epoch import EpochGate

class Queue(EpochGate):
    def __init__(self,delay,arm):
        super().__init__()
        if delay not in (100,120):raise ValueError('clock')
        self.delay=delay
        self.arm=arm
        self.pending=None
        self.rows=[]
    def frame(self,now_ms,captured_ms,version,reading,still=True):
        if now_ms!=captured_ms+100 or self.pending:raise ValueError('submission')
        late=self.arm=='lag' or (self.arm=='retry' and not self.rows)
        self.pending=(captured_ms+self.delay+40*late,captured_ms,version,reading)
        self.step(now_ms,still)
        # This is only the count available at enqueue, never used as a grant.
        return dict(count=self._count)
    def step(self,t,still):
        if self.pending is None or self.pending[0]>t:return
        ready,cap,version,word=self.pending
        if t!=ready:raise ValueError('clock skipped')
        info=super().frame(t,cap,version,word,still)
        self.rows.append(dict(ready=t,captured=cap,revision=version,word=word,still=still,**info))
        self.pending=None
