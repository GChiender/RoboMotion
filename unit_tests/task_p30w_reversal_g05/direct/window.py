from direct.probe import run, Hip
from itertools import product
from core_v03.controller import DT, _smooth, TURNS


class Window(Hip):
    def modify(self, u, omega, q, dq):
        lead, stop, mode = self.label.split("_")
        t = self.phase
        off = DT * TURNS[-1][0]
        tau = u[2, 4] / u[2, 3]
        start = {
            "clock": 0.275,
            "delay": 0.275 - off,
            "support": 0.275 - 0.08,
            "hip": 0.275 + 0.08 - tau * TURNS[-1][0],
        }[lead]
        end = {"cross": 0.5, "center": 0.55, "enter": 0.5 + 0.08, "hold": 0.5 + off}[
            stop
        ]
        f = _smooth((t - start) / (0.42 - start)) * (
            1 - _smooth((t - 0.42) / (end - 0.42))
        )
        for i, sgn in [(2, 1.0), (1, -1.0)]:
            v = sgn * max(0.0, sgn * dq[i])
            if mode == "motion":
                v *= _smooth(sgn * (u[i, 0] - q[i]) / (tau * abs(self.velocity[2])))
            if mode == "both":
                v = dq[i]
            if mode == "pair":
                v = sgn * max(0.0, (dq[2] - dq[1]) / 2)
            u[i, 0] -= f * tau * v


if __name__ == "__main__":
    run(
        Window,
        [
            "_".join(a)
            for a in product(
                ["clock", "delay", "support"],
                ["cross", "center", "enter"],
                ["motion", "both", "pair"],
            )
        ],
    )
