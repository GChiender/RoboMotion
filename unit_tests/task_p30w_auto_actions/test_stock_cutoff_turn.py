"""Closed-loop checks for the stock smoothed yaw cutoff; no device transport."""
import math
import sys
import unittest
from pathlib import Path

from test_drive import Clock, ZERO
from test_turn_control import TurnPlant

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Tools/p30w_motion'))
from auto_action_turn import execute_turn, turn_name


class StockCutoffPlant(TurnPlant):
    """10 ms Ruckig samples above the verified squared-speed threshold at ±0.18.

    See ruckig_yaw_step.cpp and the independent +0.13 trace comparison. All
    below-cutoff samples go to stand with zero wheel target. At the grounded
    step length (longer than 200 ms) both edges start at steady speed.
    """
    ONSET = (0.0,) * 15 + (0.229849043167473, 0.23333960836544, 0.234)
    STOP = (0.2325, 0.228, 0.0)

    def __init__(self, clock, gain, inertia_s, delay_ticks):
        super().__init__(clock, gain=gain)
        self.inertia_s = inertia_s
        self.delay_ns = delay_ticks * 10_000_000
        self.transition_ns = None
        self.direction = 0
        self.moving = False

    def send(self, *target):
        super().send(*target)
        if self.moving != bool(target[2]):
            self.moving = bool(target[2])
            if self.moving:
                self.direction = math.copysign(1, target[2])
            self.transition_ns = self.clock.t

    def latest_imu(self):
        while self.last < self.clock.t:
            self.last += 10_000_000
            index = -1 if self.transition_ns is None else (
                self.last - 10_000_000 - self.transition_ns - self.delay_ns
            ) // 10_000_000
            if index < 0:
                speed = self.ONSET[-1] if self.transition_ns is not None and not self.moving else 0.0
            else:
                edge = self.ONSET if self.moving else self.STOP
                speed = edge[min(index, len(edge) - 1)]
            goal = speed * self.gain * self.direction
            if self.inertia_s:
                old = self.rate
                self.rate = goal + (old - goal) * math.exp(-.01 / self.inertia_s)
                # Exact integral for constant wheel-speed target during this 10 ms interval.
                self.yaw += goal * .01 + (old - self.rate) * self.inertia_s
            else:
                self.rate = goal
                self.yaw += .01 * goal
        return self.clock.t - 10, self.clock.t + 98_500, math.remainder(self.yaw, math.tau), self.rate + .006


def exercise(angle, gain, inertia, delay_ticks):
    clock = Clock()
    plant = StockCutoffPlant(clock, gain, inertia, delay_ticks)
    events = []
    try:
        out = execute_turn(turn_name(angle), plant, lambda: None, events.append, clock=clock, turn_rate=.18)
    except RuntimeError as exc:
        return dict(angle=angle, gain=gain, inertia=inertia, delay_ms=delay_ticks*10,
                    error=math.degrees(plant.yaw)-160-angle, reason=str(exc))
    return dict(angle=angle, gain=gain, inertia=inertia, delay_ms=delay_ticks*10,
                error=out['error_deg'], settled=out['imu_settled'], zero=plant.commands[-1][1] == ZERO)


class StockCutoffAccuracy(unittest.TestCase):
    def test_gated_turns_with_quick_cutoff_on_release(self):
        for angle in (60, -60):
            for gain in (.65, .9, 1.3):
                for inertia in (0, .12):
                    for delay in (0, 2):
                        with self.subTest(angle=angle, gain=gain, inertia=inertia, delay=delay):
                            r = exercise(angle, gain, inertia, delay)
                            self.assertTrue(r.get('settled') and r['zero'], r)
                            self.assertLessEqual(abs(r['error']), 1.0)
