"""Apply the existing 1.5-tick release horizon to the unshifted target as well as its preview."""

import sys
from unittest.mock import patch
import heading_total as h
import net_candidate as lab
from heading_total import DT, ROOT


class StopRoute(h.Route):
    def next(self, tick, omega, down, cancel=False):
        cmd = super().next(tick, omega, down, cancel)
        a = self.plan
        if not cmd or a is None:
            return cmd
        rate = a.sign * a.last
        left = a.sign * (a.target - a.angle)
        if rate >= a.terminal and left <= 1.5 * DT * rate:
            a.ticks -= 1
            a.status = "released"
            return self._stop("released")
        return cmd


def simulate(k, path=None):
    with patch.object(h, "Route", StopRoute):
        return h.turn(k, path)


if __name__ == "__main__":
    with patch.object(lab, "simulate", simulate):
        lab.run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
