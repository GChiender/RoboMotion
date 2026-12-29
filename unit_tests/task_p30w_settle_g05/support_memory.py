"""Keep the drift-reset branch separate from resetting the gait. Raw stress simulations only."""

from itertools import product
import sys
import numpy as np
from posture import SupportTurn, Reserved, entry_rule
from pressure import MID
from anchor import authorize_recovery, run, groups, observed
from measure import ROOT

tests = (
    "overview",
    "focus",
    "seam",
    "early",
    "left",
    "high",
    "nominal",
    "low",
    "expanded",
    "distinct",
    "unused",
    "nearby",
    "neighborhood",
)


def inputs(name):
    if name == "extension":
        return list(
            product(
                ["step"],
                [0.9],
                [-1.3],
                [212, 214, 216, 218, 220],
                range(1, 16),
                [1],
                [150],
            )
        )
    if name == "exposed":
        return sorted(set(observed(name)) | {("step", 0.9, -1.3, 191, 5, 1, 150)})
    return groups(name)


def unexposed():
    earlier = {k for name in tests for k in groups(name)}
    return sorted(set(inputs("extra") + inputs("extension")) - earlier)


class Centered(SupportTurn):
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
        ):
            regime = entry_rule(omega, gravity, self.velocity[2])
            if regime in ("pitch", "roll") and not authorize_recovery(
                omega, gravity, self.velocity[2]
            ):
                self.recovery = "none"
                self.recovery_steps = 0
                return Reserved.step(self, omega, gravity, q, dq, command, mode)
        # Existing phase is preserved when the lean is already receding.
        # Only the stale drift memory is removed and the old joint guard applied.
        return super().step(omega, gravity, q, dq, command, mode)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:], cls=Centered, inputs=inputs)
