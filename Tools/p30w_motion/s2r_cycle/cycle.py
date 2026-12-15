"""Separate sensor sample ages from target hold. All times in 0.5 ms physics ticks."""
import numpy as np
import mujoco as mj
from s2r.native import World, Modes


class SampledWorld(World):
    def reset(self):
        super().reset()
        self.buffer = None
        self.last_tau = np.zeros((self.period, self.model.nu))

    def step(self, command):
        d, m = self.data, self.model
        if self.buffer is None:
            self.buffer = (d.qvel[3:6].copy(), self.gravity(), d.qpos[self.qi], d.qvel[self.vi])
        mit = self.actor.step(*self.buffer, command)
        if self.previous is None:
            self.previous = mit.copy()
            self.previous[:,0] = self.actor.q0
            self.previous[:,1] = 0.
        for start, end in self.intervals:
            active = np.where((self.delay > start)[:,None], self.previous, mit)
            q, dq, ff, kp, kd, effort = active.T
            cap = np.minimum(effort, self.limit)
            for i in range(start, end):
                tau = ff + kp*(q-d.qpos[self.qi]) + kd*(dq-d.qvel[self.vi])
                d.ctrl[self.ai] = np.clip(tau, -cap, cap)
                self.last_tau[i] = d.ctrl
                mj.mj_step(m, d)
            if end == self.imu_at:
                gyro, gravity = d.qvel[3:6].copy(), self.gravity()
            if end == self.joints_at:
                pos, vel = d.qpos[self.qi], d.qvel[self.vi]
        self.buffer = (gyro, gravity, pos, vel)
        self.previous = mit
        self.steps += 1
        if any(x.number for x in d.warning) or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            raise RuntimeError('integration fault')


def plant(params):
    joint, imu, extra, hip_inertia, damping = params
    if (any(type(k) is not int or not 0 <= k < 40 for k in (joint, imu, extra))
            or extra+8 >= 40 or not 0 < hip_inertia < 2 or not 0 <= damping < 5):
        raise ValueError('invalid sampling or plant parameters')
    w = SampledWorld()
    w.actor = Modes(w)
    if w.period != 40 or list(w.delay) != [8]*4+[0]*12:
        raise ValueError('changed control timing')
    w.delay = w.delay + extra
    w.imu_at, w.joints_at = w.period-imu, w.period-joint
    cuts = sorted({0, w.period, w.imu_at, w.joints_at, *map(int, w.delay)})
    w.intervals = list(zip(cuts, cuts[1:]))
    w.model.dof_armature[w.vi[:4]] = hip_inertia
    w.model.dof_damping[w.vi[12:]] = damping
    w.reset()
    for _ in range(80):
        w.step([0., 0., 0.])
    return w


def choose(rows):
    return min((r for r in rows if r['stable'] and np.isfinite(r['comparison'])),
               key=lambda r: r['comparison'])
