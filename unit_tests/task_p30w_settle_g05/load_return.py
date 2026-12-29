"""Secondary raw-request load experiment. Deliberately isolated from the limited spin plan."""

import numpy as np
from core_v03.controller import DT, MID, LOW, TRACK, _smooth
from core_v03.odometry import rolling
from pressure import RawTurn, Transfer, differential, yaw_rate, DELAY


def reliability(omega, gravity, q, dq):
    """Taper the longitudinal memory using two measured entry quantities."""
    v = rolling(omega, gravity, q, dq)
    turn = (np.linalg.norm(omega) - 0.06) / (LOW - 0.06)
    travel = (np.linalg.norm(v) - 0.03) / (LOW * TRACK - 0.03)
    return 1.0 - _smooth(max(turn, travel))


class Landed(RawTurn):
    entry_check = staticmethod(reliability)

    def reset(self):
        super().reset()
        self.confidence = 0.0
        self.angular_integral = 0.0
        self.prior_sensor = None

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if np.shape(command) != (3,):
            raise ValueError("pure spin comparison")
        z = command[2]
        if not z or mode != "walk":
            self.confidence = self.angular_integral = 0.0
            self.prior_sensor = None
        if (
            self.gap
            and z < -MID
            and self.previous_request < -MID
            and abs(self.velocity[2]) < 1e-8
        ):
            self.confidence = self.entry_check(omega, gravity, q, dq)
        u = super().step(omega, gravity, q, dq, command, mode)
        if self.confidence and self.active and self.stationary and not self.ramped:
            rate = yaw_rate(omega, gravity)
            if self.prior_sensor is not None:
                prev, accepted = self.prior_sensor
                self.angular_integral += DT * (
                    accepted - 0.5 * (rate + prev)
                ) - DELAY * (rate - prev)
            self.prior_sensor = rate, self.velocity[2]
            # The inherited loop regulates the moving restart. Only replace
            # the missing integral on a stopped reference once support returns.
            gain = _smooth(self.age - 2.0) * self.confidence
            differential(u, -1.8 * gain * self.angular_integral)
        return u

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        if self.active and not self.ramped:
            self.drift[0] *= self.confidence * _smooth(self.age)
            self.drift[1] = 0.0
        Transfer._balance(self, u, omega, gravity, q, dq, f, wz, theta, blend)

    def _analytic(self, omega, gravity, q, dq, command, mode="walk"):
        u = super()._analytic(omega, gravity, q, dq, command, mode)
        if self.motion_ticks and command[2] < 0:
            # Carried right-turn phase. Blend as for the inherited FR/RL
            # swing. Only reduce a positive lower-leg extension reference.
            t = self.phase
            gate = _smooth((t - 0.05) / 0.225) * (1.0 - _smooth((t - 0.5) / 0.225))
            tau = u[10, 4] / u[10, 3]
            v = max(0.0, dq[10], (u[10, 0] - q[10]) / (tau + DT))
            u[10, 0] -= gate * DT * tau / (DT + tau) * v
        return u
