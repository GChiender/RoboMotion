"""Measure vertical momentum and contact impulses. No callbacks that alter control."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
import mid_times as mt
from review import BASE, check, close, load_trace
from mid_map import SURFACES

DEST = BASE / "mid_momentum"
QUEUES = ("nominal", "all_4ms")
WHEELS = ("FL", "FR", "RL", "RR")
RATES = ("spin", "hip", "thigh", "calf", "wheel", "tilt")
N = 3000
DT = 0.0005


def jobs():
    a = [j for j in mt.joblist() if j[0] in QUEUES]
    check(
        len(a) == 1200
        and {(j[0], j[1], j[3]) for j in a}
        == set(product(QUEUES, range(200), SURFACES)),
        "grid",
    )
    return a


class Capture(mt.Observed):
    def reset(self, **kw):
        super().reset(**kw)
        m = self.model
        check(
            m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
            and m.nv == 22
            and m.opt.timestep == DT
            and m.jnt_bodyid[0] == 1
            and not m.dof_damping[:6].any()
            and not m.dof_frictionloss[:6].any()
            and not m.opt.gravity[:2].any(),
            "unexpected dynamics",
        )
        self.floor = m.geom("floor").id
        self.lookup = {int(m.dof_bodyid[v]): j for j, v in enumerate(self.vi[12:])}
        check(
            len(self.lookup) == 4
            and all(
                self.names[12 + j].startswith(n + "_foot") for j, n in enumerate(WHEELS)
            ),
            "wheel map",
        )
        self.arr = dict(
            A=np.empty((N, 22)),
            n=np.empty((N, 3)),
            v=np.empty((N + 1, 22)),
            h=np.empty(N),
            torque=np.empty(N),
            moment=np.zeros((N, 4)),
            vi=self.vi.copy(),
        )
        self.mat = np.empty((3, 22))
        self.force = np.empty(6)

    def tick_sample(self, m, d):
        super().tick_sample(m, d)
        k = self.tick - (40 * self.frames - N)
        if k < 0:
            return
        u = self.arr
        u["v"][k] = d.qvel
        if k == 0:
            return
        i = k - 1
        # mj_step has advanced d.qpos and d.qvel, but its solved contacts,
        # xmat, cinert, and spatial velocities are still at step entry.
        mj.mj_angmomMat(m, d, self.mat, 1)
        mj.mj_subtreeVel(m, d)
        u["A"][i] = self.mat[2]
        u["h"][i] = d.subtree_angmom[1, 2]
        n = d.xmat[1, 6:]
        u["n"][i] = n
        com = d.subtree_com[1]
        lever = d.xpos[1] - com
        q = d.qfrc_constraint
        u["torque"][i] = n @ q[3:6] + lever[0] * q[1] - lever[1] * q[0]
        for s in range(d.ncon):
            c = d.contact[s]
            check(c.geom1 == self.floor and c.dim == 3, "non-wheel contact")
            index = self.lookup[int(m.geom_bodyid[c.geom2])]
            mj.mj_contactForce(m, d, s, self.force)
            f = c.frame.reshape(3, 3).T @ self.force[:3]
            u["moment"][i, index] += (c.pos[0] - com[0]) * f[1] - (
                c.pos[1] - com[1]
            ) * f[0]


def collect(j):
    with patch.object(mt, "Observed", Capture):
        z = mt.extract(j)
        (w,) = Capture.taps
        return dict(**z, **w.arr, poses=w.samples[-N - 1 :, 6:].copy())


def verify_shape(z):
    shapes = dict(
        A=(N, 22),
        n=(N, 3),
        v=(N + 1, 22),
        h=(N,),
        torque=(N,),
        moment=(N, 4),
        vi=(16,),
        poses=(N + 1, 4),
    )
    check(
        all(z[k].shape == s and np.isfinite(z[k]).all() for k, s in shapes.items()),
        "missing momentum channel",
    )
    close(z["poses"][::10], z["body"][72:, 6:], "quaternion sequence")
    close(z["v"][::10, :6], z["body"][72:, :6], "velocity sequence")
    close(np.linalg.norm(z["poses"], axis=1), 1.0, "attitude shape")
    a, x, y, b = z["poses"][:-1].T
    close(
        z["n"],
        np.stack(
            [2 * (x * b - a * y), 2 * (y * b + a * x), 1 - 2 * (x * x + y * y)], axis=1
        ),
        "stale or shifted state",
    )
    close(z["moment"].sum(axis=1), z["torque"], "different contact torque")
    close(np.einsum("ij,ij->i", z["v"][:-1], z["A"]), z["h"], "momentum mismatch")


def decomposition(v, A, n, vi):
    check(sorted(vi.tolist()) == list(range(6, 22)), "joint map")
    close(A[:, :3], 0.0, "unexpected translation")
    dot = lambda u, w: np.einsum("ij,ij->i", u, w)
    idx = A[:, 3:6]
    I = dot(idx, n)
    check((I > 0.0).all() and np.max(abs(n[:, 0])) < 0.95, "singularity")
    yaw = dot(v[:, 4:6], n[:, 1:]) / (1 - n[:, 0] ** 2)
    spin = dot(A, v) / I
    tilt = -dot(idx, v[:, 3:6] - yaw[:, None] * n) / I
    g = {}
    for k, idset in zip(RATES[1:5], vi.reshape(4, 4), strict=True):
        g[k] = -dot(A[:, idset], v[:, idset]) / I
    close(spin + tilt + sum(g.values()), yaw, "rate mismatch")
    return dict(body_rate=yaw, inertia=I, spin=spin, tilt=tilt, **g)


def analyze(j, z):
    ref = mt.assess(j, z)
    verify_shape(z)
    d = decomposition(z["v"][1:], z["A"], z["n"], z["vi"])
    a, x, y, b = z["poses"].T
    theta = np.degrees(
        np.unwrap(np.arctan2(2 * (a * b + x * y), 1 - 2 * (b * b + y * y)))
    )
    ix = np.arange(2000, 2961, 40)
    end = int(ix[np.argsort(theta[ix], kind="stable")[12]])
    close(
        [theta[200] - theta[0], theta[end] - theta[200]],
        [ref["first100"], ref["later"]],
        "score",
    )
    out = []
    for lo, hi, stage in ((0, 200, "first100"), (200, end, "later")):
        s = slice(lo, hi)
        contrib = {k: np.degrees(DT * d[k][s].sum()) for k in RATES}
        recon = np.degrees(DT * d["body_rate"][s].sum())
        close(sum(contrib.values()), recon, "sum")
        delta = theta[hi] - theta[lo]
        mom = z["moment"][s].sum(axis=0) * DT
        contact = z["torque"][s].sum() * DT
        change = z["h"][hi] - z["h"][lo]
        check(abs(recon - delta) < 0.01, "integration discrepancy")
        out.append(
            dict(
                label=j[0],
                case=j[1],
                mu=j[3],
                rate=j[2]["rate"],
                phase=j[2]["phase_index"],
                stage=stage,
                start_ms=lo * 0.5,
                end_ms=hi * 0.5,
                angle=delta,
                error=ref["error"],
                reconstructed=recon,
                **contrib,
                other=delta - contrib["spin"],
                angle_residual=delta - recon,
                Ii=d["inertia"][lo],
                Imin=d["inertia"][s].min(),
                Imax=d["inertia"][s].max(),
                momentum0=z["h"][lo],
                momentum_end=z["h"][hi],
                momentum_change=change,
                impulse=contact,
                impulse_residual=change - contact,
                **{name + "_impulse": k for name, k in zip(WHEELS, mom, strict=True)},
                impulse_cancel=sum(abs(mom)) - abs(contact),
                torque_residual=np.max(
                    abs(z["moment"][s].sum(axis=1) - z["torque"][s])
                ),
                physical_sha=ref["physical_sha"],
            )
        )
    return out


def run(job):
    f = mt.path(job, DEST)
    if not f.exists():
        z = collect(job)
        analyze(job, z)
        tmp = f.with_suffix(".part")
        with tmp.open("xb") as h:
            np.savez_compressed(h, **z)
        check(not f.exists(), "output exists")
        tmp.rename(f)
    return analyze(job, load_trace(f))[-1]["angle_residual"]


def identity(a):
    return sha256(
        (repr(a) + Path(__file__).read_text() + Path(mt.__file__).read_text()).encode()
    ).hexdigest()


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--workers", type=int, choices=range(1, 31), required=True)
    parser.add_argument("--resume", action="store_true")
    opt = parser.parse_args()
    a = jobs()
    stamp = DEST / "identity.txt"
    DEST.mkdir(exist_ok=opt.resume)
    if not opt.resume:
        with stamp.open("x") as f:
            f.write(identity(a))
    check(stamp.read_text() == identity(a), "changed run")
    peak = 0.0
    with ProcessPoolExecutor(opt.workers) as pool:
        for k, v in enumerate(pool.map(run, a), 1):
            peak = max(peak, abs(v))
            if k % 40 == 0:
                print(k, "of", len(a), peak, flush=True)


if __name__ == "__main__":
    main()
