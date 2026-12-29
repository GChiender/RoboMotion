"""Localize residual saturation with exact drive taps, without changing stand."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from fixed_cases import HERE, schedule, warm, rows, tl, metrics
from torque.substeps import trace, summary, PERIOD, NAMES


def run(arg):
    v, name = arg
    rate = float(v["w"])
    gap, sign = map(int, (v["pause"], v["sign"]))
    before, after, stand = schedule("cosine", rate, 150, gap, sign, 150)
    w = warm(name, 0.9, before)
    outcome, z, raw = trace(w, after, len(after), stand)
    n = len(z["yaw"])
    t = summary(raw, 0, n * PERIOD)
    hits = z["clips"].sum(axis=0)
    assert t["clips"] == hits.sum()
    return dict(
        branch=name,
        w=rate,
        pause=gap,
        sign=sign,
        stand_ms=stand * 20,
        outcome=outcome,
        target_deg=np.degrees(0.02 * after.sum()),
        second_deg=np.degrees(np.median(np.unwrap(z["yaw"])[-25:]) - z["yaw"][0]),
        offset=z["offset"][0] * 360,
        **t,
        axes=" ".join(f"{NAMES[i]}={hits[i]}" for i in hits.nonzero()[0]),
        moving_clips=int(z["clips"][:stand].sum()),
        stand_clips=int(z["clips"][stand:].sum()),
        touch=metrics(z, 0, len(after))["touch"],
    )


if __name__ == "__main__":
    cases = [v for v in rows(HERE / "paced/edges.csv") if int(v["clips"])]
    with ProcessPoolExecutor(max_workers=8) as ex:
        result = list(ex.map(run, [(v, name) for name in sys.argv[2:] for v in cases]))
    tl.table(Path(sys.argv[1]), result)
    for r in result:
        print(
            *(
                r[k]
                for k in (
                    "branch",
                    "w",
                    "pause",
                    "first_clip_ms",
                    "axes",
                    "moving_clips",
                    "stand_clips",
                )
            )
        )
