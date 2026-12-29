"""Apply direct-restart arc retiming only while the previous brake still blends."""

from pathlib import Path
import sys
from check_grid import grid
from paired import pairs
from transition import Transition
from contact_candidate import ContactCandidate


class BrakeContact(ContactCandidate):
    def reset(self):
        super().reset()
        self.in_brake = False

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        # Capture the previous gait state before Transition clears any references.
        if self.gap:
            self.in_brake = bool(self.blend and self.scale < 1.0)
        return super().step(omega, gravity, q, dq, command, mode)

    def _direct_lift(self, u, omega, q):
        if self.in_brake:
            super()._direct_lift(u, omega, q)
        else:
            Transition._direct_lift(self, u, omega, q)


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(exist_ok=True)
    for mode in sys.argv[2:]:
        if mode == "focus":
            pairs(dst / mode, BrakeContact, "brake_contact")
        else:
            grid(dst / (mode + ".csv"), mode, BrakeContact, "brake_contact")
