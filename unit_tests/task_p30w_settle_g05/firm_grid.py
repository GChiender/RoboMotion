"""Same commands and measurement code as the original pressure sweep."""

import sys
import pressure_grid as grid
from firm_landing import Firm
from measure import ROOT
from load_grid import lab
from itertools import product

normal = grid.inputs


def plan(group):
    if group == "distinct":
        return list(
            product(
                ["step"],
                (0.5, 0.7, 0.9),
                (-1.3, 1.3),
                (174, 181, 193, 201),
                (1, 2, 3, 4, 5, 6, 8, 10, 13, 14, 20, 27, 39, 45),
                [1],
                [150],
            )
        )
    return normal(group)


if __name__ == "__main__":
    grid.RawTurn = Firm
    grid.inputs = plan
    if "affected" in sys.argv[3:]:
        grid.inputs = lab
    grid.run(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
