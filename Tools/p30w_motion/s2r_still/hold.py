"""Rear latch for the simulation filter only. Does not issue a grant or a movement."""
class Rear:
    def __init__(self):
        self.latched=False

    def update(self,blocked,rear,fault,connected):
        self.latched=bool(blocked and connected and not fault and rear in (0,1)
                          and (self.latched or rear==1))
        return self.latched
