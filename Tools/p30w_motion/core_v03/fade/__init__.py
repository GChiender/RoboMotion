"""V0.3.8. Fade the previous support phase after a settled rest, offline only."""

from ..controller import DT, TURNS, _smooth
from ..idle import REST_TICKS, QUIET_TICKS
from ..settling import Controller as Settling

__version__ = "0.3.8-sim"


def retained(ticks, direction):
    return 1.0 - _smooth(ticks * DT * TURNS[direction][0])


class Controller(Settling):
    def reset(self):
        super().reset()
        self.expiries = 0
        self.idle = 0
        self._clear_fade()

    def _clear_fade(self):
        self.anchor_phase = None
        self.hold = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        prior = self.direction
        u = super().step(omega, gravity, q, dq, command, mode)
        if mode != "walk" or not self.direction or any(command):
            # Continuous starts the first cycle with fixed support. Only its
            # later phase correction reads the offset stored at this step.
            if (
                self.anchor_phase is not None
                and self.origin
                and self.direction
                and self.spin_mix == 1.0
                and not self.combined
            ):
                swap = 0.5 if prior != self.direction else 0.0
                offset = (self.anchor_phase + swap + 0.5) % 1.0 - 0.5
                self.offset = offset * retained(self.hold, prior)
                self.elapsed = (self.age + self.offset) % 1.0
            self.idle = 0
            self._clear_fade()
        else:
            self.idle = min(REST_TICKS, self.idle + 1)
            if (
                self.idle == REST_TICKS
                and self.quiet_frames >= QUIET_TICKS
                and not self.blend
                and not any(self.velocity)
            ):
                if self.anchor_phase is None:
                    self.anchor_phase = self.elapsed
                else:
                    self.hold += 1
                    if retained(self.hold, self.direction) == 0.0:
                        self._forget()
                        self.expiries += 1
                        self.idle = 0
                        self._clear_fade()
            else:
                self._clear_fade()
        return u
