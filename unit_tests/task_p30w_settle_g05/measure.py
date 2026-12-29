"""Exact delegation to the frozen evaluation. Only the controller and angle plan vary."""

from pathlib import Path
from contextlib import contextmanager
from itertools import product
import numpy as np
import run_arc as sim
from arc import Limited, AimPlan
from arc_contact import Contact
from fixed_cases import schedule, tl, rows
from check_grid import warm
from restart_map import yaw
from settle import Profile, Plan, Direct

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "task_p30w_arc_g05"


@contextmanager
def use(cls, plan):
    before = (sim.Limited, sim.AimPlan)
    try:
        sim.Limited, sim.AimPlan = cls, plan
        yield
    finally:
        sim.Limited, sim.AimPlan = before


def angle(key=("angle", 0.9, 1.3, 150, 175), cls=Profile, plan=Plan, out=None):
    with use(cls, plan):
        return sim.simulate((out, *key))


def straight(key=("step", 0.9, -1.3, 150, 2, 1, 150), cls=Direct, out=None):
    sh, mu, r, n, g, s, m = key
    a, b, c = schedule(*key[:1], *key[2:])
    w = warm(mu, [], cls)
    rec = sim.Recorder(w, len(a) + len(b))
    for v in a:
        rec.tick(v)
    for i, v in enumerate(b):
        rec.tick(v, c is not None and i >= c)
    d = rec.finish()
    j = len(a)
    end = len(d["request"])
    u = d["accepted"]
    y = np.degrees(np.unwrap(d["yaw"]))
    f = d["normal"][40 * j :, 2]
    peak = int(f.argmax())
    idx = np.flatnonzero(f[:peak] > 0)
    flight = (peak - (1 + idx[-1] if idx.size else 0)) * 0.5
    mask = f <= 0.0
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    longest = (
        max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), default=0) * 0.5
    )
    vel = d["body"][-1000:, :6]
    v, om = [np.linalg.norm(vx, axis=1).max() for vx in np.split(vel, 2, axis=1)]
    ref = np.degrees(sum(b) * 0.02)
    if out:
        np.savez_compressed(out / f"{sh}_{mu}_{r}_{n}_{g}.npz", **d, start=j)
    return dict(
        shape=sh,
        mu=mu,
        r=r,
        n=n,
        pause=g,
        m=m,
        target=ref,
        error=np.median(y[-25:]) - y[j] - ref,
        ref_change=np.max(abs(d["reference"] - d["request"])),
        peak_xy=np.linalg.norm(d["pos"][j:, :2] - d["pos"][j, :2], axis=1).max(),
        flight=flight,
        longest=longest,
        clips=d["clips"].sum(),
        pre=(abs(d["pre"]) >= 15.0).sum(),
        wheel=(abs(d["mit"][:, 12:, 1]) >= 15.0).sum(),
        quiet500=int(v < 0.03 and om < 0.06),
        **sim.response(d, j, end),
        **{"cycle_" + k: v for k, v in sim.response(d, 0, end).items()},
    )
