"""Keep one terminal tick only if prior deflection covers one such command."""

from last_hold import Candidate, keep
from core_v03.controller import DT, LOW


def measured(sign, remaining, rate, forecast):
    return keep(sign, remaining, rate, forecast) and -sign * forecast >= DT * LOW


class Conservative(Candidate):
    criterion = staticmethod(measured)
