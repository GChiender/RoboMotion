"""Run a fixed right-stance candidate against the full raw comparison."""

from itertools import product
import sys
from measure import ROOT
from posture import SupportTurn, plans, grid


def groups(name):
    if name == "neighborhood":
        return list(
            product(["step"], [0.9], [-1.3], range(174, 209), range(1, 17), [1], [150])
        )
    return plans(name)


def run(folder, workers, labels, cls=SupportTurn):
    grid.RawTurn = cls
    grid.inputs = groups
    grid.run(folder, labels, workers)


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:])
