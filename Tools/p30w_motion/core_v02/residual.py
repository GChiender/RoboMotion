"""Bounded simulation-only residuals over the analytic gait."""

import numpy as np

from core_v02.controller import Controller

LIMIT = np.repeat([0.004, 0.006, 0.006, 0.15], 4)
SLEW = LIMIT * 0.25


class Residual(Controller):
    """Accept one raw Gaussian sample for one controller tick. Off by default."""

    def __init__(self, joint_range, *, enabled=False):
        self.bounds = np.asarray(joint_range, dtype=float).copy()
        if (
            self.bounds.shape != (12, 2)
            or not np.isfinite(self.bounds).all()
            or (self.bounds[:, 0] >= self.bounds[:, 1]).any()
        ):
            raise ValueError("invalid joint bounds")
        self.enabled = enabled
        super().__init__()

    def reset(self):
        super().reset()
        self.pending_action = None
        self.delta = np.zeros(16)

    def request(self, action):
        self.pending_action = None
        raw = np.asarray(action, dtype=float)
        if raw.shape != (16,) or not np.isfinite(raw).all():
            raise ValueError("expected 16 finite residuals")
        self.pending_action = raw.copy()

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        raw, self.pending_action = self.pending_action, None
        mit = super().step(omega, gravity, q, dq, command, mode=mode)
        if not (
            self.enabled and raw is not None and mode == "walk" and np.any(command)
        ):
            self.delta.fill(0.0)
            return mit

        # Project the sampled residual only. Gains, feedforward and caps stay analytic.
        self.delta += np.clip(LIMIT * np.tanh(raw) - self.delta, -SLEW, SLEW)
        base = np.r_[mit[:12, 0], mit[12:, 1]]
        mit[:12, 0] = np.clip(mit[:12, 0] + self.delta[:12], *self.bounds.T)
        mit[12:, 1] = np.clip(mit[12:, 1] + self.delta[12:], -15.0, 15.0)
        self.delta = np.r_[mit[:12, 0], mit[12:, 1]] - base
        return mit


# Logical leg observation offset from core_design/policy_contract.json.
Q0 = np.r_[[-0.05, 0.05, -0.05, 0.05], np.repeat([0.82, -1.6], 4)]


class History:
    """One walk episode. Discard on reset, mode change, bad data or a missed tick."""

    def __init__(self):
        self.frames = np.zeros((5, 53), dtype=np.float32)
        self.next_tick = None

    def observe(self, world, command):
        if self.next_tick is not None and world.tick != self.next_tick:
            raise ValueError("discontinuous simulation history")
        previous = np.zeros(16)
        if self.next_tick is not None:
            previous[:12] = world.mit[:12, 0] - Q0
            previous[12:] = world.mit[12:, 1] * 0.05
        frame = np.concatenate(
            (
                world.gyro * 0.25,
                world.down,
                world.q_sample[:12] - Q0,
                world.dq_sample * 0.05,
                previous,
                command,
            )
        ).astype(np.float32)
        if frame.shape != (53,) or not np.isfinite(frame).all():
            raise ValueError("invalid walk observation")
        if self.next_tick is None:
            self.frames[:] = frame
        else:
            self.frames[:-1] = self.frames[1:]
            self.frames[-1] = frame
        self.next_tick = world.tick + world.period
        return self.frames.flatten()
