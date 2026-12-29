"""Second simulation-only candidate. Split vertical extension vs timing by entry speed."""

from pathlib import Path
import sys
from check_grid import grid
from paired import pairs
from extension import Engagement
from impact.lift import correct_lift


class ContactCandidate(Engagement):
    def __init__(self):
        super().__init__("net_rear_impedance")

    @property
    def correct_extension(self):
        return self.ramped

    def _direct_lift(self, u, omega, q):
        if self.rested:
            super()._direct_lift(u, omega, q)
        else:
            correct_lift(self, u, omega, q, "causal", rate_scale=True, rear_only=True)


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True)
    for mode in sys.argv[2:]:
        if mode == "focus":
            pairs(dst / mode, ContactCandidate, "contact")
        else:
            grid(dst / (mode + ".csv"), mode, ContactCandidate, "contact")
