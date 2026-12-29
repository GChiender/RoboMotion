"""Independent first waypoint tracking on the original 144 right/left histories."""

from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from run_arc import simulate, tl


def waypoints():
    return product(["both"], [0.5, 0.7, 0.9], [-1.3, 1.3], range(150, 174), [50])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(simulate, [(None, *job) for job in waypoints()]))
    tl.table(path / "scores.csv", rows)
    print(
        len(rows),
        "release",
        sum(r["status"] == "released" for r in rows),
        "first_max",
        max(abs(r["first_deg"] - r["first_request_deg"]) for r in rows),
        "second_max",
        max(abs(r["error"]) for r in rows),
        "max_speed",
        max(r["cycle_wz"] for r in rows),
        "quiet500",
        sum(r["quiet500"] for r in rows),
    )
