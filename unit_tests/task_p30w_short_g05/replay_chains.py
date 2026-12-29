"""Paired old D command replay in continuous worlds and 36 sustained turns."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
from fixed_cases import OLD, World, cd, simulate, metrics, tl
from check_grid import warm
from transition import Transition
from support_runs import real, synthetic, MU


def chain(job):
    branch, mu, tag = job
    group = CASES[:1] if tag == "D02" else CASES[1:]
    d = group[0].d
    w = cd.physical(World(controller=CLS()), mu)
    w.reset(**real.observed_initial(d))
    status, z = simulate(w, d["u"], mu, True)
    assert status == "complete", job
    stem = f"{tag}_{mu}"
    with np.load(OLD / "carrier" / f"{stem}_carrier.npz") as old:
        np.testing.assert_array_equal(d["board_ns"], old["board_ns"])
        for key in ("cmd", "accepted"):
            np.testing.assert_array_equal(z[key], old[key])
        same = [k for k in z if np.array_equal(z[k], old[k])]
    np.savez_compressed(OUT / f"{stem}_{branch}.npz", **z, board_ns=d["board_ns"])
    y = np.degrees(np.unwrap(z["yaw"]))
    delta = y - y[0] - (group[0].y - group[0].y[0])
    v, om = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    return [
        dict(
            branch=branch,
            mu=mu,
            event=a.tag,
            source=a.status,
            outcome=status,
            equal_fields=len(same),
            total_fields=len(z),
            **metrics(z, a.on, a.end),
            err600=delta[a.off + 30] - delta[a.off] if a.off + 30 < len(y) else None,
            stop_ok=int(v < 0.03 and om < 0.06) if a.end == len(y) else None,
        )
        for a in group
    ]


def stress(job):
    branch, mu, rate, shape = job
    w = warm(mu, [], CLS)
    seq = synthetic(rate, shape)
    cmd = np.zeros((len(seq), 3))
    cmd[:, 2] = seq
    status, z = simulate(w, cmd, mu)
    assert status == "complete", job
    with np.load(OLD / "carrier" / f"S_{mu}_{rate}_{shape}_carrier.npz") as old:
        for k in old.files:
            np.testing.assert_array_equal(z[k], old[k], err_msg=k)
        total = len(old.files)
    v, om = map(np.linalg.norm, np.split(w.data.qvel[:6], 2))
    return dict(
        branch=branch,
        mu=mu,
        rate=rate,
        shape=shape,
        outcome=status,
        equal_fields=total,
        **metrics(z, 0, len(seq)),
        stop_ok=int(v < 0.03 and om < 0.06),
    )


if __name__ == "__main__":
    OUT = Path(sys.argv[1])
    OUT.mkdir(exist_ok=False)
    _, CASES = tl.load()
    if sys.argv[2:] == ["brake_contact"]:
        from brake_contact import BrakeContact as CLS

        names = ["brake_contact"]
    else:
        assert not sys.argv[2:]
        CLS = Transition
        names = ["transition"]
    with ProcessPoolExecutor(max_workers=9) as ex:
        events = [
            r for g in ex.map(chain, product(names, MU, ["D02", "D04"])) for r in g
        ]
        tl.table(OUT / "chains.csv", events)
        print("D replays", len(events), flush=True)
        results = list(
            ex.map(
                stress,
                product(
                    names,
                    MU,
                    [-1.3, 1.3, -0.36, 0.36, -0.18, 0.18],
                    ["direct", "smooth"],
                ),
            )
        )
        tl.table(OUT / "stress.csv", results)
        print("sustained", len(results), flush=True)
