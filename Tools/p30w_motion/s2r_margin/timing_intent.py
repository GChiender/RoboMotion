"""Exploratory command veto. This only labels low yaw rates in recorded data."""
from math import isfinite
from .timing import Gate, M


class IntentGate(Gate):
    def __init__(self,parallel=True):
        super().__init__()
        self.parallel=parallel
        self.intent=None

    def command(self,now,yaw):
        self.advance(now)
        self.intent=(now,yaw)

    def check(self,now):
        why=self.status(now)
        if why=='overlap' and self.parallel:
            # Require two trailing 500 ms windows, jointly covering >=250 ms.
            if self.stamp-self.q>=500*M and min(self.prev.stamp)-self.q>=250*M:
                why='quiet'
        if why!='quiet':
            return why,False
        if self.intent is None or now-self.intent[0]>80*M:
            return 'missing_yaw',False
        yaw=self.intent[1]
        if not isfinite(yaw) or abs(yaw)>.01:
            return 'active_yaw',False
        event=self.active
        self.active=False
        return 'quiet',event
