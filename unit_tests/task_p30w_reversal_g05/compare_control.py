from phase_ablation import (
    Reverse as Parent,
    np,
    DT,
    ROLL,
    SIDE,
    TRACK,
    MID,
    YAW_CAP,
    _smooth,
    TURNS,
    brake_arc,
    yaw_rate,
)
from brake_contact import BrakeContact


class Reverse(Parent):
    strategy = "band_std_plateau"

    def reset(self):
        super().reset()
        self.incoming = 0
        self.frozen = 0.0
        self.yawcmd = 0.0

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        prev = self.previous_request
        gap = self.gap
        v0 = self.velocity[2]
        u = BrakeContact.step(self, omega, gravity, q, dq, command, mode)
        yaw = command[2]
        pure = mode == "walk" and not any(command[:2]) and not any(self.velocity[:2])
        self.boost = 0.0
        if not pure or abs(yaw) <= MID or yaw * self.flip <= 0:
            self.flip = 0
            self.debt = self.yawcmd = 0.0
        if (
            pure
            and gap
            and prev * yaw < 0
            and min(abs(prev), abs(yaw)) > MID
            and v0 * yaw < -1e-8
        ):
            self.flip = np.sign(yaw)
            self.incoming = abs(v0) / YAW_CAP
            self.prior_rate = yaw_rate(omega, gravity)
            self.frozen = 0.0
        if not self.flip:
            return u
        rot = yaw_rate(omega, gravity)
        gain_type, ref, limit = self.strategy.split("_")
        self.debt += DT * (self.yawcmd - (self.prior_rate + rot) / 2) - 0.005 * (
            rot - self.prior_rate
        )
        self.yawcmd = yaw
        self.prior_rate = rot
        v = self.velocity[2]
        if self.flip * v <= MID or self.origin != self.flip:
            return u
        error = self.debt - brake_arc(v)
        f = TURNS[self.flip][0]
        if ref == "old":
            error += yaw * DT
        if ref == "tail":
            error -= yaw * DT
        if ref == "half":
            error -= yaw * 2 * DT
        if ref == "slip":
            error -= yaw * DT * (3 if v > 0 else 2)
        if ref == "delay":
            error -= yaw * DT * (1 - self.incoming) * 3
        if ref == "arc":
            error -= yaw * DT * (2 + 3 * (1 - self.incoming))
        if ref == "brake":
            error -= yaw * DT * (2 + 3 * (1 - self.incoming) * int(v > 0))
        if ref == "fixed":
            error -= yaw * DT * 2
        if self.age <= 1:
            self.frozen = error
        gain = {
            "band": 4 * f,
            "phase": 4 * f / 0.55,
            "swing": 4 * f / 0.45,
            "slower": 4 * f * self.incoming,
            "rate": 4 * f * _smooth(self.incoming),
            "grad": 4 * f * (0.55 + 0.45 * self.incoming),
        }[gain_type]
        if ref in ("arc", "brake", "fixed"):
            gain *= _smooth(self.incoming) if v > 0 else 1.0
        blend = _smooth(self.age - 1) * _smooth((abs(v) - MID) / (YAW_CAP - MID))
        demand = blend * gain * error
        signed = -SIDE * np.sign(demand)
        room = np.min(15.0 - signed * u[12:, 1])
        budget = max(0, room / (TRACK * ROLL) - DT * 5)
        if limit == "plateau":
            budget = min(budget, 2 * YAW_CAP)
        if limit == "short":
            budget = min(budget, 5 / f)
        if limit == "max":
            budget = min(budget, 3 * YAW_CAP)
        self.boost = np.sign(demand) * min(abs(demand), budget)
        u[12:, 1] -= SIDE * (TRACK * ROLL) * self.boost
        return u
