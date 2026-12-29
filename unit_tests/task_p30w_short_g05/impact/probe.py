"""Forecast restart diagnostics with paired prehistories and unchanged commands."""

from pathlib import Path
import sys
from itertools import product, groupby
from concurrent.futures import ProcessPoolExecutor
import numpy as np

if __package__:
    from .lift import Lift
else:
    from lift import Lift
from fixed_cases import HERE, cd, World, tl, schedule, keycase, ZERO, metrics
from torque.substeps import trace, PERIOD, LH, MS


def run(job):
    name, shape = job
    before, after, stand = schedule(*keycase(shape))
    w = cd.physical(World(controller=Lift(name)), 0.9)
    for _ in range(65):
        w.step(ZERO, "stand")
    for v in before:
        w.step((0.0, 0.0, v))
    status, z, raw = trace(w, after, len(after), stand)
    with np.load(HERE / "forecast" / f"forecast_{shape}.npz") as f:
        for k in ("cmd", "accepted"):
            np.testing.assert_array_equal(z[k], f[k][: len(z[k])])
        np.testing.assert_array_equal(z["pos"][0], f["pos"][0])
        if name == "none":
            for k in z:
                np.testing.assert_array_equal(z[k], f[k])
    n = PERIOD * 24
    fz = raw["normal"][:n, 2]
    ok = status == "complete"
    target = np.degrees(0.02 * after.sum())
    angle = (
        np.degrees(np.median(np.unwrap(z["yaw"])[-25:]) - z["yaw"][0]) if ok else None
    )
    return dict(
        variant=name,
        shape=shape,
        status=status,
        ticks=len(z["yaw"]),
        angle=angle,
        target=target,
        error=angle - target if ok else None,
        peak_N=fz.max(),
        peak_ms=fz.argmax() * MS,
        window_N=np.convolve(fz, np.ones(PERIOD) / PERIOD, mode="valid").max(),
        air_ms=MS
        * max((sum(1 for _ in g) for zero, g in groupby(fz == 0) if zero), default=0),
        impulse_Ns=fz.sum() * 0.0005,
        all_N=raw["normal"][:n].max(),
        whole_RL_N=raw["normal"][:, 2].max(),
        full_all_N=raw["normal"].max(),
        lh_margin=raw["margin"][:n, LH].min(),
        margin=raw["margin"].min(),
        **metrics(z, 0, len(after)),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    assert not out.exists()
    with ProcessPoolExecutor(max_workers=5) as ex:
        data = list(ex.map(run, product(sys.argv[2:], ("step", "smooth"))))
    tl.table(out, data)
    for r in data:
        print(
            *[
                round(r[k], 3) if isinstance(r[k], (float, np.float64)) else r[k]
                for k in "variant shape status error peak_N window_N air_ms all_N whole_RL_N full_all_N lh_margin margin clips touch peak_tilt_deg peak_xy_m".split()
            ]
        )
