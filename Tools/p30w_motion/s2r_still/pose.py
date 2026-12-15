"""Simulation-only hip trim from the delivered gyro during an ordinary forward stop."""
import numpy as np
from s2r_earlystop import coast


LIMIT = .030
GAIN = .8
BAND = .040
WINDOW = 20
SIGNS = np.array([1., 1., -1., -1.])


class Rule:
    def __init__(self):
        self.base = coast.Rule('split')
        self.forward = False
        self.active = False
        self.ticks = 0
        self.angle = 0.

    def update(self, cmd, cap, gz, raw):
        if not np.isfinite(gz) or cmd.shape != (3,) or not np.isfinite(cmd).all():
            raise ValueError('control sample')
        zero = np.max(abs(cmd)) <= 1.e-10
        first = self.base.moving
        leg = self.base.update(zero, cap, gz, raw)
        if not zero:
            self.forward = bool(1.e-10 < cmd[0] <= .025 and np.max(abs(cmd[1:])) <= 1.e-10)
            self.active = False
            self.ticks = 0
            self.angle = 0.
            return leg
        if first:
            self.active = bool(self.forward and cap and leg is not raw)
        if not self.active:
            return leg
        self.ticks += 1
        self.angle += .02*gz
        if self.ticks == WINDOW and abs(self.angle) <= BAND:
            self.active = False
        trim = np.sign(self.angle)*min(LIMIT, GAIN*max(0., abs(self.angle)-BAND))
        if trim == 0.:
            return leg
        changed = leg.copy()
        changed[:4] += trim*SIGNS
        return changed


def attach(world, mode, log):
    if mode != 'split':
        raise ValueError('split mode required')
    rule = Rule()
    actor = world.actor.step
    cap = False
    def step(omega, down, q, v, cmd):
        nonlocal cap
        y = actor(omega, down, q, v, cmd)
        raw = y[:12, 0].copy()
        gz = float(omega[2])
        cap = bool(np.max(abs(cmd)) <= 1.e-10 and (cap or np.max(abs(q[-4:])) >= 12.49))
        leg = rule.update(cmd, cap, gz, raw)
        log.append((raw, gz, rule.base.mix.n))
        if leg is raw:
            return y
        out = y.copy()
        out[:12, 0] = leg
        return out
    world.actor.step = step


def reconstruct(raw, gz, zero, cap, cmd, ob):
    """Independent vector replay from logged, unmodified actuator inputs; ob is unnecessary."""
    n = len(raw)
    if (raw.shape != (n, 12) or cmd.shape != (n, 3) or gz.shape != (n,) or cap.shape != (n,)
            or zero.shape != (n,) or not np.array_equal(zero, abs(cmd).max(axis=1) <= 1.e-10)
            or not all(np.isfinite(x).all() for x in (raw, gz, cmd))):
        raise ValueError('audit arrays')
    out = raw.copy()
    chosen = {}
    starts = np.flatnonzero(np.diff(np.r_[0, zero, 0])).reshape(-1, 2)
    for i, j in starts:
        if not i or not cap[i] or abs(raw[i, :4] - raw[i-1, :4]).max() < .20:
            continue
        duration = 6 if abs(gz[i]) <= .025 else 12
        chosen[int(i)] = duration
        k = min(i+duration-1, j)
        t = np.arange(1, k-i+1)[:, None]/duration
        out[i:k] = raw[i-1] + (raw[i:k]-raw[i-1])*t
        if not (1.e-10 < cmd[i-1, 0] <= .025 and abs(cmd[i-1, 1:]).max() <= 1.e-10):
            continue
        angle = np.cumsum(gz[i:j]*.02)
        if len(angle) >= WINDOW and abs(angle[WINDOW-1]) <= BAND:
            angle[WINDOW:] = 0.
        correction = np.clip(GAIN*(angle-np.clip(angle, -BAND, BAND)), -LIMIT, LIMIT)
        out[i:j, :2] += correction[:, None]
        out[i:j, 2:4] -= correction[:, None]
    return out, chosen
