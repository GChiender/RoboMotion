"""MuJoCo 3.3.7: read reaction on each wheel, with pre-step point velocities."""

from copy import copy
import mujoco as mj
import numpy as np
from timeline import need
from core_v01.controller import LIMBS

TICK = 0.0005
BASE = 1
FIELDS = (
    "jx",
    "jy",
    "jz",
    "angular_z",
    "rolling_z",
    "side_z",
    "slip_roll",
    "slip_side",
    "slip",
    "work_roll",
    "work_side",
    "edge_load",
    "tangent",
    "positive_work",
    "support_s",
)


def world_force(frame, load, orientation):
    return orientation * (frame.T @ load[:3])


def momenta(m, d):
    # Establish exact pose kinematics at each boundary without modifying the solver history.
    probe = copy(d)
    mj.mj_forward(m, probe)
    mj.mj_subtreeVel(m, probe)
    return np.r_[
        m.body_subtreemass[BASE] * probe.subtree_linvel[BASE],
        probe.subtree_angmom[BASE, 2],
    ]


def map_geom(m):
    return {
        m.geom(k + "_foot_0").id: (i, m.joint(k + "_foot_joint").id)
        for i, k in enumerate(LIMBS)
    }


def physical(w, mu=0.7, ratio=100.0):
    m = w.model
    need(
        m.opt.timestep == TICK
        and int(m.opt.cone) == int(mj.mjtCone.mjCONE_ELLIPTIC)
        and int(m.opt.integrator) == int(mj.mjtIntegrator.mjINT_EULER)
        and m.npair == 0,
        "unexpected solver",
    )
    need(mu in (0.5, 0.7, 0.9) and ratio in (3.0, 100.0), "undeclared contact setting")
    # Equal-priority geom max. Floor alone at 0.5 cannot reduce the 0.7 wheel.
    ids = list(map_geom(m))
    f = m.geom("floor").id
    need(
        m.geom_friction[f, 0] == 0.5
        and np.all(m.geom_friction[ids, 0] == 0.7)
        and np.all(m.geom_priority[ids] == m.geom_priority[f]),
        "nominal contact",
    )
    m.geom_friction[ids, 0] = mu
    m.opt.impratio = ratio
    return w


class Interval:
    def __init__(self, w, mu):
        m, d = w.model, w.data
        self.ids = map_geom(m)
        self.floor = m.geom("floor").id
        self.mu = mu
        self.total = np.zeros((4, len(FIELDS)))
        self.before = momenta(m, d)
        self.mass = m.body_subtreemass[BASE]
        self.jac = np.empty((3, m.nv))
        self.load = np.empty(6)
        self.k = 0
        self.peak_force = self.peak_moment = self.peak_ratio = 0.0
        self.geom_count = 0
        self.free_count = 0
        self.max_support = 0
        self.min_support = 4
        self.samples = []

    def add(self, m, d, velocity):
        # mj_step with Euler has advanced qpos, qvel. Contacts, xaxis,
        # xmat, subtree_com, jacobians and constraint forces are from step start.
        accumulated = np.zeros((4, len(FIELDS)))
        com = d.subtree_com[BASE]
        moment = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.efc_address < 0:
                continue
            a, b = c.geom
            if a == self.floor:
                geom, sign = b, 1
            elif b == self.floor:
                geom, sign = a, -1
            else:
                raise ValueError("nonfloor contact")
            need(geom in self.ids and c.dim == 3, "unexpected support or torque")
            need(c.friction[0] == c.friction[1] == self.mu, "effective friction")
            mj.mj_contactForce(m, d, i, self.load)
            f = world_force(c.frame.reshape(3, 3), self.load, sign)
            fx, fy, fz = f
            need(fz >= 0.0 and fz == self.load[0], "wrong normal")
            if not fz:
                continue
            self.geom_count += 1
            idx, jid = self.ids[geom]
            point = c.pos
            x, y, z = point - com
            moment[0] += y * fz - z * fy
            moment[1] += z * fx - x * fz
            moment[2] += x * fy - y * fx
            mj.mj_jac(m, d, self.jac, None, point, m.geom_bodyid[geom])
            vx, vy, _ = self.jac @ velocity
            ax, ay, _ = d.xaxis[jid]
            norm = np.hypot(ax, ay)
            need(norm > 1e-12, "wheel vertical")
            ax, ay = ax / norm, ay / norm
            vr, vs = ay * vx - ax * vy, ax * vx + ay * vy
            fr, fs = ay * fx - ax * fy, ax * fx + ay * fy
            shear = np.hypot(fx, fy)
            usage = shear / (fz * self.mu)
            self.peak_ratio = max(usage, self.peak_ratio)
            accumulated[idx, :-1] += (
                fx,
                fy,
                fz,
                x * fy - y * fx,
                (-x * ax - y * ay) * fr,
                (x * ay - y * ax) * fs,
                fz * abs(vr),
                fz * abs(vs),
                fz * np.hypot(vr, vs),
                fr * vr,
                fs * vs,
                fz * (usage >= 0.99),
                shear,
                max(0, fr * vr + fs * vs),
            )
        accumulated[:, -1] = accumulated[:, 2] > 0
        count = int(accumulated[:, -1].sum())
        self.min_support = min(count, self.min_support)
        self.max_support = max(count, self.max_support)
        self.free_count += int(count == 0)
        self.samples.append(accumulated.copy())
        self.total += accumulated * TICK
        self.k += 1
        # Free joint generalized angular force is local about the root origin.
        F = accumulated[:, :3].sum(axis=0)
        M = d.xmat[BASE].reshape(3, 3).T @ (moment + np.cross(com - d.xpos[BASE], F))
        self.peak_force = max(self.peak_force, abs(F - d.qfrc_constraint[:3]).max())
        self.peak_moment = max(self.peak_moment, abs(M - d.qfrc_constraint[3:6]).max())

    def finish(self, w):
        m, d = w.model, w.data
        dp = momenta(m, d) - self.before
        totals = self.total.sum(axis=0)
        expected = totals[:4].copy()
        expected[:3] += self.mass * m.opt.gravity * self.k * TICK
        residual = dp - expected
        need(abs(totals[3] - totals[4] - totals[5]) < 1.0e-9, "yaw components")
        need(self.peak_force < 1e-7 and self.peak_moment < 1e-7, "root wrench closure")
        diag = dict(
            ticks=self.k,
            geom_samples=self.geom_count,
            zero_support_ticks=self.free_count,
            min_support=self.min_support,
            max_support=self.max_support,
            max_usage=self.peak_ratio,
            peak_force_N=self.peak_force,
            peak_moment_Nm=self.peak_moment,
            dp_residual_Ns=np.linalg.norm(residual[:3]),
            dL_residual_Nms=residual[3],
            dL_z=dp[3],
            expected_L_z=expected[3],
            total_Ns=totals[2],
            total_work_J=totals[9] + totals[10],
        )
        rows = []
        for name, v in zip((*LIMBS, "all"), (*self.total, totals), strict=True):
            n = v[2]
            rows.append(
                dict(
                    wheel=name,
                    **dict(zip(FIELDS, v, strict=True)),
                    v_roll_m_s=v[6] / n if n else None,
                    v_side_m_s=v[7] / n if n else None,
                    v_tan_m_s=v[8] / n if n else None,
                    near_limit_share=v[11] / n if n else None,
                    weighted_usage=v[12] / (self.mu * n) if n else None,
                )
            )
        return diag, rows, np.asarray(self.samples)
