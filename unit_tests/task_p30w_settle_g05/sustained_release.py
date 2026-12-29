"""Require two successive, already available deflection estimates. Pure simulation."""

from math import isfinite
from one_step import measured, Conservative
from core_v03.controller import DT, LOW


def qualifies(sign, remaining, rate, forecast, older):
    return bool(
        older is not None
        and isfinite(older)
        and -sign * older >= DT * LOW
        and measured(sign, remaining, rate, forecast)
    )


class Sustained(Conservative):
    older = None
    proposed = False

    def criterion(self, sign, remaining, rate, forecast):
        self.proposed = measured(sign, remaining, rate, forecast)
        return qualifies(sign, remaining, rate, forecast, self.older)

    def next(self, tick, omega, down, cancel=False):
        command = super().next(tick, omega, down, cancel)
        # At decision k the controller still holds the observation computed
        # at k-1. Only now cache it as the older value for decision k+1.
        if self.status == "running" and self.plan is not None and command:
            self.older = self.controller.hip_forecast
        return command
