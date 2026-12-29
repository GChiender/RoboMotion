"""Development probes for unannounced mode changes, scored separately from spin trials."""

from concurrent.futures import ProcessPoolExecutor
import sys
import shutil
import numpy as np
from core_v01.__main__ import simulate
from core_v03.controller import Controller
from dev import HERE, freeze, write


def change(z):
    folder, stage, kind, w = z
    cmd = (0.0, 0.0, w)
    end = {
        "arc": (0.4, 0.0, w),
        "cross": (0.0, 0.16, 0.0),
        "reverse": (0.0, 0.0, -w),
        "slow": (0.0, 0.0, 0.18 * np.sign(w)),
    }[kind]
    s = (
        [("initial", "stand", (0, 0, 0))] * 65
        + [("one", "walk", cmd)] * 150
        + [("two", "walk", end)] * 150
        + [("stop", "stand", (0.0, 0.0, 0.0))] * 75
    )
    r = dict(stage=stage, kind=kind, w=w, request=end)
    try:
        ctl = Controller(stage)
        v = simulate(s, {}, controller=ctl)
        r["shaped"] = ctl.shaped_positions.tolist()
        with (folder / f"{stage}-{kind}-{w:+.2f}.npz").open("xb") as f:
            np.savez_compressed(f, **v)
        d = np.diff(v["saturation"], axis=0, prepend=0)
        r.update(
            clips=int(d.sum()),
            who=np.argwhere(d).tolist(),
            speed=float(np.linalg.norm(v["post_final_qvel"][:3])),
            rate=float(np.linalg.norm(v["post_final_qvel"][3:6])),
            tilt=float(
                np.degrees(np.arccos(np.clip(-v["observation"][:, 5], -1, 1))).max()
            ),
        )
    except Exception as e:
        r.update(error=str(e))
    return r


if __name__ == "__main__":
    folder = HERE / "development" / sys.argv[1]
    stages = sys.argv[2:]
    frozen = freeze(folder, stages)
    shutil.copyfile(__file__, folder / "transition.py")
    with ProcessPoolExecutor(8) as pool:
        out = list(
            pool.map(
                change,
                [
                    (folder, stage, kind, w)
                    for stage in stages
                    for kind in ("arc", "cross", "reverse", "slow")
                    for w in (0.18, -0.18, 0.36, -0.36, 1.3, -1.3)
                ],
            )
        )
    for row in out:
        if (
            "error" in row
            or row["clips"]
            or row["speed"] >= 0.03
            or row["rate"] >= 0.06
        ):
            print(row)
    write(folder / "switch.json", out)
