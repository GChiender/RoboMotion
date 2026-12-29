"""V0.3.7 simulation only. Forget an inactive gait after a verified rest."""

from ..settling import Controller as Settling

__version__ = "0.3.7-sim"

REST_TICKS = 75
QUIET_TICKS = 10


class Controller(Settling):
    def reset(self):
        super().reset()
        self.idle = 0
        self.expiries = 0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        # The parent checks the input and updates the measured quiet interval.
        # The inactive gait clock can only affect a later restart.
        u = super().step(omega, gravity, q, dq, command, mode)
        if mode == "walk" and self.direction and not any(command):
            self.idle = min(REST_TICKS, self.idle + 1)
            if (
                self.idle == REST_TICKS
                and self.quiet_frames >= QUIET_TICKS
                and not self.blend
                and not any(self.velocity)
            ):
                self._forget()
                self.expiries += 1
                self.idle = 0
        else:
            self.idle = 0
        return u
