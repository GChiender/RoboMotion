"""Floating-base MuJoCo dynamics with independent per-joint command clocks."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from .controller import Controller, NAMES, DT, Q_STAND, targets

HERE = Path(__file__).resolve().parent


class World:
    names = NAMES

    def __init__(self, xml_transform=None, *, controller=None, delays_ms=None):
        xml = (HERE / "plant.xml").read_bytes()
        self.card = json.loads((HERE / "plant.json").read_text())
        if sha256(xml).hexdigest() != self.card["xml_sha256"]:
            raise ValueError("plant digest mismatch")
        spec = xml.decode()
        self.model = m = mj.MjModel.from_xml_string(
            xml_transform(spec) if xml_transform else spec
        )
        self.data = mj.MjData(m)
        self.controller = controller if controller is not None else Controller()
        if tuple(self.controller.names) != self.names:
            raise ValueError("joint order")
        ids = [m.joint(n).id for n in self.names]
        self.joint_range = m.jnt_range[ids[:12]]
        self.qi = m.jnt_qposadr[ids]
        self.vi = m.jnt_dofadr[ids]
        self.ai = [m.actuator("motor_" + n).id for n in self.names]
        self.limits = np.array([self.card["effort_limits"][n] for n in self.names])
        params = [self.card["effective_parameters"][n] for n in self.names]
        m.dof_damping[self.vi] += [p["extra_damping_nm_s_rad"] for p in params]
        delay = np.asarray(
            [p["delay_ms"] for p in params] if delays_ms is None else delays_ms, float
        )
        ticks = delay / (m.opt.timestep * 1000)
        self.period = round(DT / m.opt.timestep)
        if (
            self.period != 40
            or ticks.shape != (16,)
            or not np.isfinite(ticks).all()
            or np.any(delay < 0)
            or np.any(delay > 40)
            or not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-9)
            or abs(self.period * m.opt.timestep - DT) > 1e-10
        ):
            raise ValueError("invalid delay or period")
        self.delay = np.rint(ticks).astype(int)
        self.groups = [
            (int(v), np.flatnonzero(self.delay == v)) for v in np.unique(self.delay)
        ]
        self.contact_callback = None
        self.reset()

    def reset(self, *, q=None, dq=None, quat=None, omega=None):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        self.controller.reset()
        d.qpos[:3] = 0.0
        for idx, val, dst, size in (
            (self.qi, Q_STAND if q is None else q, d.qpos, 16),
            (self.vi, dq, d.qvel, 16),
            (slice(3, 7), quat, d.qpos, 4),
            (slice(3, 6), omega, d.qvel, 3),
        ):
            if val is not None:
                if np.shape(val) != (size,) or not np.isfinite(val).all():
                    raise ValueError("initial state")
                dst[idx] = val
        if abs(np.linalg.norm(d.qpos[3:7]) - 1) > 1e-3:
            raise ValueError("wxyz")
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        mj.mj_forward(m, d)
        floor = []
        for i in np.flatnonzero(m.geom_bodyid):
            a, s = d.geom_xmat[i, 6:], m.geom_size[i]
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                extent = abs(a) @ s
            else:
                extent = s[0] * np.linalg.norm(a[:2]) + s[1] * abs(a[2])
            floor.append(d.geom_xpos[i, 2] - extent)
        d.qpos[2] = -min(floor)
        mj.mj_forward(m, d)
        self.gyro = d.qvel[3:6].copy()
        self.down = self.gravity()
        self.q_sample = d.qpos[self.qi]
        self.dq_sample = d.qvel[self.vi]
        self.tick = 0
        self.pending = deque()
        self.active = targets(d.qpos[self.qi], 0.0)
        self.mit = self.active.copy()
        self.saturation = np.zeros(16, dtype=int)

    def gravity(self):
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, self.data.qpos[3:7])
        return -mat[6:9]

    def step(self, command, mode="walk"):
        m, d = self.model, self.data
        self.mit = np.array(
            self.controller.step(
                self.gyro, self.down, self.q_sample, self.dq_sample, command, mode=mode
            ),
            float,
            copy=True,
        )
        if (
            self.mit.shape != (16, 6)
            or not np.isfinite(self.mit).all()
            or np.any(self.mit[:12, 0] < self.joint_range[:, 0])
            or np.any(self.mit[:12, 0] > self.joint_range[:, 1])
            or np.any(self.mit[:, 5] <= 0)
            or np.any(self.mit[:, 3:] < 0)
            or np.any(self.mit[:, 5] > self.limits)
        ):
            raise ValueError("invalid controller output")
        entries = [(self.tick + lag, idx, self.mit[idx]) for lag, idx in self.groups]
        self.pending = deque(sorted([*self.pending, *entries], key=lambda e: e[0]))
        end = self.tick + self.period
        while self.tick < end:
            while self.pending and self.pending[0][0] <= self.tick:
                _, idx, rows = self.pending.popleft()
                self.active[idx] = rows
            stop = min(end, self.pending[0][0]) if self.pending else end
            q, v, ff, kp, kd, cap = self.active.T
            for _ in range(stop - self.tick):
                tau = ff + kp * (q - d.qpos[self.qi]) + kd * (v - d.qvel[self.vi])
                self.saturation += abs(tau) > cap
                d.ctrl[self.ai] = np.clip(tau, -cap, cap)
                mj.mj_step(m, d)
                self.tick += 1
                # At 50 Hz consume the strictly preceding 200 Hz IMU and
                # 500 Hz joint samples, not an oracle from the integration endpoint.
                if self.tick == end - 10:
                    self.gyro = d.qvel[3:6].copy()
                    self.down = self.gravity()
                if self.tick == end - 4:
                    self.q_sample = d.qpos[self.qi]
                    self.dq_sample = d.qvel[self.vi]
                if self.contact_callback is not None:
                    self.contact_callback(m, d)
        if (
            any(w.number for w in d.warning)
            or not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
            or abs(d.time - self.tick * m.opt.timestep) > 1e-7
        ):
            raise RuntimeError("physics invalid")
        return self.mit.copy()
