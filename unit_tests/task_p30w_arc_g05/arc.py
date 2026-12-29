"""Pure rotation governor. Simulation only, no plant access."""

import numpy as np
from joined import Joined
from brake_contact import BrakeContact
from core_v03.controller import DT, YAW_CAP, LOW, SIDE, ROLL, TRACK, Q_STAND, _smooth
from reverse import SLEW, DELAY, yaw_rate, brake_arc


class Limited(Joined):
    """Opt-in pure spin profile for the virtual P30W. See budget.csv."""

    ceiling = YAW_CAP - 5 * DT * SLEW

    def reset(self):
        super().reset()
        self.braking = False
        self.weight = 0.0

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        if command[2]:
            self.braking = abs(command[2]) < self.ceiling and (
                self.braking or abs(command[2]) < abs(self.velocity[2])
            )
        if mode == "stand" and self.turn_tail:
            self.braking = True
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        self.weight = (
            _smooth(1 - abs(self.velocity[2]) / self.ceiling) if self.braking else 0.0
        )
        u[:12, 0] += self.weight * (Q_STAND[:12] - u[:12, 0])
        return u

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or any(command[:2])
            or mode not in ("stand", "walk")
        ):
            raise ValueError("pure spin or stand only")
        z = command[2]
        if not np.isfinite(z) or abs(z) > YAW_CAP:
            raise ValueError("invalid mode or request")
        z = np.clip(z, -self.ceiling, self.ceiling)
        # Keep Joined stance and guards, omit Reverse's unbudgeted boost.
        u = BrakeContact.step(self, omega, gravity, q, dq, (0.0, 0.0, z), mode)
        # Base servo gain while stepping. Once stance is restored replace the
        # lost stepping feedback with a second damping term, never a yaw target.
        velocity = u[12:, 1]
        brake = (
            SIDE
            * TRACK
            * ROLL
            * 3.0
            * self.weight
            * omega[2]
            * (2 if not self.blend else 1)
        )
        room = np.min(15.0 - TRACK * ROLL * DT * SLEW - np.sign(brake) * velocity)
        velocity += np.sign(brake) * np.minimum(abs(brake), max(0.0, room))
        return u


class AimPlan:
    """Explicit angle request, separate from a timed pulse. One shot."""

    ceiling = Limited.ceiling
    horizon = ceiling / SLEW
    terminal = LOW
    residual = brake_arc(LOW)

    def __init__(self, target):
        if not np.isfinite(target) or target == 0:
            raise ValueError("require finite nonzero angle")
        self.target = float(target)
        self.sign = np.sign(target)
        self.angle = 0.0
        self.last = None
        self.ticks = 0
        self.status = "running"
        self.timeout = int(np.ceil((abs(target) / self.ceiling * 2 + 2) / DT))

    def next(self, omega, gravity, *, cancel=False):
        if self.status != "running":
            return 0.0
        if cancel or self.ticks >= self.timeout:
            self.status = "cancelled" if cancel else "timeout"
            return 0.0
        if (
            np.shape(omega) != (3,)
            or np.shape(gravity) != (3,)
            or not np.isfinite([omega, gravity]).all()
            or gravity[2] > -0.65
            or abs(np.linalg.norm(gravity) - 1.0) > 0.001
        ):
            self.status = "invalid"
            return 0.0
        rate = yaw_rate(omega, gravity)
        if self.last is not None:
            self.angle += DT * (rate + self.last) / 2 + DELAY * (rate - self.last)
        self.last = rate
        rem = self.sign * (self.target - self.angle)
        if rem <= self.residual:
            self.status = "released"
            return 0.0
        self.ticks += 1
        return self.sign * np.clip(rem / self.horizon, self.terminal, self.ceiling)


def envelope(initial, target, ticks, cap=Limited.ceiling):
    """Directed reference bounds for a reversal. Angles in rad, periods in ticks.

    Only initial rates opposing the target (or zero). The cap limits request,
    not an already accepted incoming rate. No assertion on physical acceleration.
    """
    if (
        not np.isfinite([initial, target, cap]).all()
        or not 0 < cap <= YAW_CAP
        or abs(initial) > YAW_CAP
        or initial * target > 0
        or target == 0
        or type(ticks) is not int
        or ticks < 1
    ):
        raise ValueError("invalid reversal")
    v0 = -abs(initial)
    d = SLEW * DT

    def maximum(n, stop=False):
        if stop and v0 < -n * d - 1e-12:
            return None

        # Intersection of forward acceleration and backward braking envelopes.
        # Sum the two capped arithmetic progressions without allocating N samples.
        def ramp(start, count):
            k = min(count, max(0, int((cap - start) / d)))
            return k * start + d * k * (k + 1) / 2 + (count - k) * cap

        if stop:
            split = min(n, int((n - v0 / d) / 2))
            return DT * (ramp(v0, split) + ramp(-d, n - split)), 0.0
        return DT * ramp(v0, n), min(cap, v0 + d * n)

    def min_ticks(stop):
        def feasible(n):
            r = maximum(n, stop)
            if not r:
                return False
            a, v = r
            return a + (0.0 if stop else brake_arc(v)) >= abs(target) - 1e-12

        lo, hi = 0, 1
        while not feasible(hi):
            lo, hi = hi, 2 * hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid
        return hi

    a, v = maximum(ticks)
    s = maximum(ticks, True)
    return dict(
        at_deadline=a,
        with_tail=a + brake_arc(v),
        stop_by_deadline=s[0] if s else None,
        min_active=min_ticks(False),
        min_incl_stop=min_ticks(True),
    )
