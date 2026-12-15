"""Only observations released on the simulated control clock can revoke a grant."""
class Watch:
    def __init__(self):
        self.last=-20;self.pending={};self.stop=None;self.reason=''
    def step(self,t,packet=None):
        if t!=self.last+20 or (t%100 and packet is not None):raise ValueError('cadence')
        self.last=t
        if t%100==0:self.pending[t+40]=packet
        if t in self.pending:
            p=self.pending.pop(t)
            reason=('missing' if p is None else 'stale' if p[0]!=t-40 else
                'uncertain' if p[2] else 'occupied' if p[1] else '')
            if reason and self.stop is None:self.stop=t;self.reason=reason
        return self.reason
