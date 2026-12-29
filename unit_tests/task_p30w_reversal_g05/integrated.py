"""Offline-only composition. Never imported by the production controller."""

from reverse import Reverse
from direct.direct import Direct
from shape.drift import Drift


class Integrated(Reverse, Direct, Drift):
    """Independent reversal, first-swing and rolling-drift interventions."""

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        # Join starts its counter only on a cold start. Transition can also
        # restart a smaller right request while an earlier one is braking.
        if self.edge and self.active and self.ramped and not self.restarting:
            self.start_ticks = 1
            self.start_dir = -1
        return super()._analytic(omega, gravity, q, dq, command, mode)
