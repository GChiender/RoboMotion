"""Decompose pre-impact vertical speeds at each recorded early peak. Offline replay only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
from fixed_cases import rows, warm, tl, cd
from check_grid import warm as new_world
from transition import Transition
from brake_contact import BrakeContact
from torque.substeps import trace, PERIOD, WINDOW, MS


def resolve(job):
    row, path, cls = job
    with np.load(path / row["record"]) as f:
        before, after, loads = f["before"], f["after"], f["normal"][: PERIOD * WINDOW]
    k = int(loads[:, 2].argmax())
    assert k * MS == float(row["early_peak_ms"])
    w = (
        new_world(0.9, before, cls)
        if row["branch"] != "forecast"
        else warm("forecast", 0.9, before)
    )
    wheels = cd.map_geom(w.model)
    pre = w.data.qvel.copy()
    events = []
    tick = w.tick

    def sample(m, d):
        if w.tick - tick - 1 == k:
            assert m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
            for j in range(d.ncon):
                c = d.contact[j]
                g = next((i for i in c.geom if i in wheels and wheels[i][0] == 2), None)
                if g is None or c.efc_address < 0:
                    continue
                assert abs(c.frame[2]) > 1 - 1e-8
                force = np.empty(6)
                mj.mj_contactForce(m, d, j, force)
                jac = np.empty((3, m.nv))
                mj.mj_jac(m, d, jac, None, c.pos, m.geom_bodyid[g])
                # The Euler tap is after integration. Check the cached Jacobian
                # against MuJoCo's pre-integration point velocity.
                products = jac[2] * pre
                vel = np.empty(6)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, g, vel, 0)
                vz = vel[5] + np.cross(vel[:3], c.pos - d.geom_xpos[g])[2]
                np.testing.assert_allclose(products.sum(), vz, atol=1e-8, rtol=0)
                events.append((force[0], products))
        pre[:] = d.qvel

    w.contact_callback = sample
    status, _, raw = trace(w, after, WINDOW, None)
    assert status == "complete"
    np.testing.assert_array_equal(raw["normal"], loads)
    weights, vectors = zip(*events)
    np.testing.assert_allclose(sum(weights), loads[k, 2], atol=1e-8, rtol=0)
    v = np.average(vectors, axis=0, weights=weights)
    parts = dict(
        base_z=v[2],
        rotation=sum(v[3:6]),
        **dict(zip(("hip", "thigh", "calf", "wheel"), v[w.vi[2::4]])),
    )
    np.testing.assert_allclose(sum(parts.values()), v.sum(), atol=1e-8, rtol=0)
    off = 0
    while off < k and loads[k - off - 1, 2] == 0:
        off += 1
    return dict(
        record=row["record"],
        peak_ms=k * MS,
        unloaded_before_ms=off * MS,
        contacts=len(events),
        peak_n=sum(weights),
        vz_mps=v.sum(),
        **parts,
    )


if __name__ == "__main__":
    brake = sys.argv[2:] == ["--brake"]
    run, cls = ("brake", BrakeContact) if brake else ("final", Transition)
    table = Path(__file__).resolve().parent / run / "focus/paired.csv"
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(
            ex.map(resolve, [(row, table.parent, cls) for row in rows(table)])
        )
    tl.table(Path(sys.argv[1]), results)
