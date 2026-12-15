"""Decision layer, using observation messages only. A veto cannot initiate a task."""
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_traction.hold_guard import Conservative


class Safety(Conservative):
    def __init__(self):
        super().__init__(True)
        self.connection=GPTWatch()
        self.connected=True

    def sample(self,t,visual,clear,beat):
        self.connected=self.connection.check(t,beat)
        if not self.connected:self.trip(self.connection.reason)
        if visual['fault']:self.trip(visual['fault'])
        hazard=visual['block'] or not clear
        self.cross(t,hazard,clear and not hazard)
        return not self.fault and not hazard and (not self.blocked or self.releasable(t))
