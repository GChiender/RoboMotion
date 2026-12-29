from direct.probe import run, Hip
from core_v03.controller import _smooth, YAW_CAP, MID


class Envelope(Hip):
    def _analytic(self, *args, **kwargs):
        if self.edge:
            self.previous_speed = abs(self.velocity[2])
        return super()._analytic(*args, **kwargs)

    def modify(self, u, omega, q, dq):
        t = self.phase
        weight = _smooth((t - 0.275) / 0.145) * (1 - _smooth((t - 0.42) / 0.08))
        v = self.previous_speed
        tau = u[2, 4] / u[2, 3]
        gap = YAW_CAP - v
        amp = {
            "lag": _smooth((gap - 5 * tau) / (5 * tau)),
            "laghalf": _smooth((gap - 5 * tau) / (2.5 * tau)),
            "lagstep": float(gap >= 5 * tau),
            "mid": _smooth((YAW_CAP - v) / (YAW_CAP - MID)),
            "energy": 1 - (v / YAW_CAP) ** 2,
            "weight": _smooth(gap / YAW_CAP),
        }[self.label]
        for i, sgn in [(2, 1.0), (1, -1.0)]:
            rate = sgn * max(0.0, sgn * dq[i])
            u[i, 0] -= weight * amp * tau * rate


if __name__ == "__main__":
    run(
        Envelope, ["lag", "laghalf", "lagstep", "mid", "energy", "weight"], range(2, 14)
    )
