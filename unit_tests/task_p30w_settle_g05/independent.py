"""New combinations for a frozen spin planner. Never opens any G05 evaluation set."""

from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib, sys
import numpy as np
from measure import ROOT, tl, angle, sim, Profile, Plan
from fixed_cases import World, ZERO
from core_v01 import scenes
from suite import summarize


def matrix(label):
    if label == "independent":
        return product(
            ["angle", "both"],
            [0.55, 0.65, 0.75, 0.85],
            [-1.3, 1.3],
            [143, 158, 179],
            [16, 27, 43, 68, 99, 136, 193],
        )
    if label == "long":
        return product(
            ["angle", "both"],
            [0.5, 0.7, 0.9],
            [-1.3, 1.3],
            [150],
            [14, 25, 50, 75, 100, 125, 150, 175, 200],
        )
    if label == "sites":
        return [
            ("both", 0.7, r, 150, 50, site)
            for r, site in product((-1.3, 1.3), scenes.layouts())
        ]
    raise KeyError(label)


@contextmanager
def setup(info, site, tail):
    orig = (sim.warm, sim.Recorder, sim.TAIL)
    layout = scenes.layouts()[site] if site else None

    def warm(mu, seq, cls):
        assert not seq
        opt = (
            {}
            if layout is None
            else {"xml_transform": lambda xml: scenes.room_xml(xml, layout)}
        )
        w = sim.cd.physical(World(controller=cls(), **opt), 0.7)
        ids = list(sim.cd.map_geom(w.model))
        w.model.geom_friction[ids, 0] = mu
        np.testing.assert_equal(w.model.geom_friction[ids, 0], mu)
        assert w.model.geom_friction[w.model.geom("floor").id, 0] == 0.5 <= mu
        if site:
            w.contact_callback = scenes.Contact(w.model)
        for _ in range(65):
            w.step(ZERO, "stand")
        if site:
            assert not w.contact_callback.hit
        return w

    class Observe(orig[1]):
        def __init__(self, w, ticks):
            if site:
                self.guard = w.contact_callback
                self.xy = np.empty((ticks * sim.SUB, 2))
            super().__init__(w, ticks)

        def sample(self, model, data):
            if site:
                self.guard(model, data)
                self.xy[self.count] = data.qpos[:2]
            super().sample(model, data)

        def finish(self):
            d = super().finish()
            if site:
                info["clearance_m"] = scenes.min_clearance(
                    layout, self.xy[: self.count]
                )
                info["hit"] = self.guard.hit or ""
            off = len(d["request"]) - tail
            y = np.degrees(np.unwrap(d["yaw"]))
            info.update(
                zero_ticks=tail,
                drift_after_1500_deg=np.median(y[-25:])
                - np.median(y[off + 50 : off + 75]),
                range_last500_deg=np.ptp(y[-25:]),
                budget_projection=self.w.controller.projections,
                demand=self.w.controller.demand_peak,
                allocated=self.w.controller.allocated_peak,
                mit_hash=hashlib.sha256(d["mit"].tobytes()).hexdigest(),
            )
            return d

    try:
        sim.warm, sim.Recorder, sim.TAIL = warm, Observe, tail
        yield
    finally:
        sim.warm, sim.Recorder, sim.TAIL = orig


def run(job):
    group, key = job
    site = key[5] if len(key) > 5 else ""
    info = dict(group=group, site=site)
    with setup(info, site, 200 if group == "long" else 75):
        try:
            result = angle(key[:5])
        except (ValueError, AssertionError, KeyError) as e:
            return {
                **info,
                **dict(zip("mode mu r n m".split(), key[:5], strict=True)),
                "status": repr(e),
            }
    return {**info, **result}


def study(path, groups, workers):
    path.mkdir(exist_ok=False, parents=True)
    files = ["settle.py", "measure.py", "independent.py"]
    (path / "controller.sha256").write_text(
        "".join(
            f"{hashlib.sha256((ROOT / f).read_bytes()).hexdigest()}  {f}\n"
            for f in files
        )
    )
    with ProcessPoolExecutor(workers) as pool:
        for g in groups:
            rec = list(pool.map(run, [(g, p) for p in matrix(g)]))
            tl.table(
                path / (g + ".csv"),
                sorted(rec, key=lambda r: r["status"] != "released"),
            )
            summarize(rec)
            print(
                "failures",
                sum(r["status"] != "released" for r in rec),
                "largest drift",
                max(
                    abs(d["drift_after_1500_deg"])
                    for d in rec
                    if d["status"] == "released"
                ),
                flush=True,
            )


if __name__ == "__main__":
    study(ROOT / sys.argv[1], sys.argv[3:], int(sys.argv[2]))
