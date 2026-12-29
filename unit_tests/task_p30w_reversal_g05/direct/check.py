from direct.direct import Direct
from direct.probe import run
from brake_contact import BrakeContact
from pathlib import Path
from fixed_cases import rows
import sys
import numpy as np


class Validate(Direct):
    def _analytic(self, *args, **kwargs):
        if self.label == "prior":
            return BrakeContact._analytic(self, *args, **kwargs)
        return super()._analytic(*args, **kwargs)

    def _direct_lift(self, *args, **kwargs):
        if self.label == "prior":
            return BrakeContact._direct_lift(self, *args, **kwargs)
        return super()._direct_lift(*args, **kwargs)


if __name__ == "__main__":
    run(Validate, ["prior", "direct"], range(1, 31))
    data = rows(Path(sys.argv[1]))
    for label in ("prior", "direct"):
        for gaps in (range(6, 14), range(1, 31)):
            values = [
                r for r in data if r["label"] == label and int(r["pause"]) in gaps
            ]
            print(label, len(values))
            for k in ["early", "smooth", "full", "four", "early4", "error", "xy"]:
                v = abs(np.array([float(r[k]) for r in values]))
                print(k, round(v.mean(), 3), round(v.max(), 3))
