"""Contact frame velocities at first-window peak of RL. Offline diagnostics only."""

from check_grid import warm
from fixed_cases import schedule, cd, tl
from torque.substeps import trace
from brake_contact import BrakeContact
from direct.direct import Direct
from pathlib import Path
import sys
import numpy as np
import mujoco as mj


def sample(gap, cls):
    a, b, c = schedule("step", -1.3, 150, gap, 1, 150)
    w = warm(0.9, a, cls)
    geom = next(g for g, item in cd.map_geom(w.model).items() if item[0] == 2)
    p = w.data.qvel.copy()
    mark = w.tick
    measurements = []

    def hook(m, d):
        j = w.tick - mark - 1
        for n in range(d.ncon):
            ct = d.contact[n]
            if geom not in ct.geom or ct.efc_address < 0:
                continue
            jf = np.empty((3, m.nv))
            mj.mj_jac(m, d, jf, None, ct.pos, m.geom_bodyid[geom])
            rel = jf @ p
            load = np.empty(6)
            mj.mj_contactForce(m, d, n, load)
            measurements.append((j, rel, jf[:, w.vi[2]] * p[w.vi[2]], load))
        p[:] = d.qvel

    w.contact_callback = hook
    status, d, r = trace(w, b, 24, None)
    peak = int(np.argmax(r["normal"][:, 2]))
    subset = [it for it in measurements if it[0] == peak]
    total = sum(x[3][0] for x in subset)
    np.testing.assert_allclose(total, r["normal"][peak, 2])
    v, hip = [sum(x[i] * x[3][0] for x in subset) / total for i in (1, 2)]
    return dict(
        pause=gap,
        branch=cls.__name__,
        peak_ms=0.5 * peak,
        load_n=total,
        slip_mps=np.linalg.norm(v[:2]),
        vertical_mps=v[2],
        hip_lateral_mps=np.linalg.norm(hip[:2]),
        hip_vertical_mps=hip[2],
        hip_tau_nm=r["demand"][peak, 2],
    )


if __name__ == "__main__":
    rows = [sample(g, c) for c in [BrakeContact, Direct] for g in range(6, 14)]
    tl.table(Path(sys.argv[1]), rows)
