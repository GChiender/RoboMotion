"""Limit right-turn recovery to measured tilt that is growing along the corrected axis."""

import sys
import numpy as np
from posture import SupportTurn, entry_rule, Reserved
from pressure import H, MID
from pressure_final import groups, grid
from measure import ROOT, rows
from bilateral import grid_for


def authorize_recovery(omega, gravity, accepted):
    regime = entry_rule(omega, gravity, accepted)
    if regime == "running":
        return True
    pendulum = np.sqrt(H / 9.81)
    # Compare the energy of angular displacement and angular velocity to
    # the same 0.06 rad/s used for quiet rotation, on the pendulum horizon.
    if regime == "roll":
        tilt = abs(gravity[1])
        return tilt > abs(gravity[0]) and np.hypot(omega[0], tilt / pendulum) > 0.06
    if regime == "pitch":
        return -gravity[0] > max(0.06 * pendulum, abs(gravity[1]))
    return False


class Anchored(SupportTurn):
    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if (
            np.shape(command) != (3,)
            or not np.isfinite(command).all()
            or any(command[:2])
        ):
            raise ValueError("pure spin only")
        if (
            mode == "walk"
            and command[2] < -MID
            and self.gap
            and self.previous_request < -MID
            and not authorize_recovery(omega, gravity, self.velocity[2])
        ):
            self.recovery = "none"
            self.recovery_steps = 0
            return Reserved.step(self, omega, gravity, q, dq, command, mode)
        return super().step(omega, gravity, q, dq, command, mode)


def observed(label):
    if label == "exposed":
        from contact_response import affected

        jobs = set(affected())
        for file in ("hip_stance/high.csv", "verified/guarded/neighborhood.csv"):
            jobs.update(
                (
                    "step",
                    float(r["mu"]),
                    float(r["r"]),
                    int(r["n"]),
                    int(r["pause"]),
                    1,
                    int(r["m"]),
                )
                for r in rows(ROOT / file)
                if r["status"] != "ok"
            )
        return sorted(jobs)
    return groups(label)


def run(folder, workers, labels, cls=Anchored, inputs=observed):
    grid.RawTurn = cls
    grid.inputs = inputs
    grid.run(folder, labels, workers)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
