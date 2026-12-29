"""Analytic slow-spin simulation variant. No live I/O or trained policy."""

from ..braking import Controller as Brake
from ..controller import FORE

__version__ = "0.3.3-sim"


class Controller(Brake):
    def _slow(self, u, wz, vx, request, f, err, handover, legs, wheels):
        super()._slow(u, wz, vx, request, f, err, handover, legs, wheels)
        # The slow template already corrects yaw with wheel feedback and
        # the integrated hip sweep. Drop its instantaneous hip proportional
        # term with the same blend used to introduce it in the parent.
        if legs and self.slow_mix:
            u[:4, 0] += self.slow_mix * 0.205 * FORE * err
