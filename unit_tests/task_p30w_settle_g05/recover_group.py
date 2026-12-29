"""Re-run only whole missing chunks of a frozen simulation. Never replace prior data."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from review import BASE, select, check, rows
from net_review import ID, sections
from measure import tl
import net_stop
import full_imu


def missing(folder, name, keys, step):
    check(folder.is_dir(), "base directory missing")
    for start in range(0, len(keys), step):
        file = folder / f"{name}_{start:04d}.csv"
        part = keys[start : start + step]
        if file.exists():
            data = rows(file)
            select(data, ID, part)
            sections(data)
            continue
        yield file, part


def run(which, workers):
    if which == "stop":
        directory, label, n, fn = BASE / "stop", "same", 360, net_stop.simulate
    elif which == "fine":
        directory, label, n, fn = BASE / "fine", "same", 240, full_imu.simulate
    else:
        raise ValueError("development only")
    with ProcessPoolExecutor(workers) as executor:
        for path, part in missing(directory, label, full_imu.grids(label), n):
            d = list(executor.map(fn, part))
            tl.table(path, sorted(d, key=lambda x: -len(x)))
            select(rows(path), ID, part)
            ok, bad = sections(rows(path))
            print(
                path.name,
                len(d),
                len(bad),
                max(abs(float(r["error"])) for r in ok),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
