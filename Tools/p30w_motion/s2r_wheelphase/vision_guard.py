"""Post-commit guard in a single serialized simulation. No robot interface."""
from dataclasses import dataclass
from s2r_hipphase.guard_gate import Frame
from s2r_hipphase.guard_depth import observe
from .vision_trigger import require

@dataclass(frozen=True)
class Map:
    scope:str
    stamp:int
    rev:int
    block:bool

@dataclass(frozen=True)
class Health:
    scope:str
    stamp:int
    valid:bool

class Watch:
    """One lease for one approved mission only. There is deliberately no resume."""
    def __init__(self,scope,start,rev,mask):
        require(type(scope) is str and scope.strip() and type(start) is int and start>=0
                and type(rev) is int and rev>=0,'invalid lease')
        self.scope=scope
        self.rev=rev
        self.now=start
        self.mask=mask
        self.first_ms=-1
        self.first_reason=''
        self.clear_now=False

    def _reason(self,t,m,h,p):
        if t!=self.now+20:return 'clock'
        if (type(m) is not Map or type(m.scope) is not str or m.scope!=self.scope or
            type(m.stamp) is not int or m.stamp!=t):return 'map'
        if type(m.rev) is not int or m.rev!=self.rev:return 'revision'
        if m.block is not False:return 'blocked'
        if (type(h) is not Health or type(h.scope) is not str or h.scope!=self.scope or
            type(h.stamp) is not int or h.stamp!=t or h.valid is not True):return 'health'
        if p is None:return 'drop'
        if type(p) is not Frame or type(p.scope) is not str or p.scope!=self.scope:return 'identity'
        if type(p.captured) is not int or p.captured!=t-20:return 'stamp'
        if type(p.received) is not int or not p.captured<=p.received<=t:return 'late'
        return observe(self.mask,p.pixels)[0]

    def step(self,now,layer,health,frame):
        require(type(now) is int and now>self.now,'non-monotone tick')
        reason=self._reason(now,layer,health,frame)
        self.now=now
        self.clear_now=reason=='clear'
        if self.first_ms>=0:return 'hold'
        if self.clear_now:return 'continue'
        self.first_ms=now
        self.first_reason=reason
        return 'stop'
