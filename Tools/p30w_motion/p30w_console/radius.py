"""Estimate a body-centre path radius from complete manual simulation ticks."""

from collections import deque
import numpy as np


def fit(points, sign):
    """Orthogonal circle fit in world XY. Heading is a quality check, never the radius."""
    p = np.asarray(points)
    if len(p) < 40:
        return dict(reason="short")
    if not np.isfinite(p).all():
        return dict(reason="invalid")
    yaw = np.unwrap(p[:, 2])
    if sign * (yaw[-1] - yaw[0]) < np.pi / 6:
        return dict(reason="angle")
    xy = p[:, :2] - p[:, :2].mean(axis=0)
    if np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() < 0.1:
        return dict(reason="short")
    # Algebraic initial estimate followed by geometric least squares.
    c, _, rank, _ = np.linalg.lstsq(2 * xy, (xy * xy).sum(axis=1), rcond=None)
    if rank != 2:
        return dict(reason="straight")
    for _ in range(18):
        vec = c - xy
        r = np.linalg.norm(vec, axis=1)
        if r.min() < 1e-8:
            return dict(reason="invalid")
        unit = vec / r[:, None]
        step = np.linalg.lstsq(unit - unit.mean(axis=0), r.mean() - r, rcond=None)[0]
        if np.linalg.norm(step) < 1e-8:
            break
        c += step
    else:
        return dict(reason="invalid")
    a = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
    angle = float(np.degrees(a[-1] - a[0]))
    if angle * sign < 30:
        return dict(reason="angle")
    radius = float(r.mean())
    rms = float(r.std())
    if rms > min(0.02, 0.08 * radius):
        return dict(reason="residual")
    return dict(
        radius=radius,
        rms=rms,
        arc=angle,
        center=(c + p[:, :2].mean(axis=0)).tolist(),
        reason="fit",
    )


class Turns:
    """One segment per uninterrupted velocity pair, updated every complete 20 ms step."""

    def __init__(self):
        self.history = deque(maxlen=100)
        self.last_path = []
        self.points = deque(maxlen=400)
        self.current = None
        self.stable = 0

    def trail(self):
        if self.current is None:
            return self.last_path
        return [
            [round(float(x), 3), round(float(y), 3)]
            for i, (x, y, _) in enumerate(self.points)
            if i % 4 == 0
        ]

    def measure(self):
        m = self.current
        result = dict(
            center=None,
            radius=None,
            rms=None,
            arc=None,
            samples=len(self.points),
            reason="ramp",
        )
        if self.points:
            try:
                result.update(fit(self.points, np.sign(m["w"])))
            except np.linalg.LinAlgError:
                result.update(reason="invalid")
        self.current = {**m, **result}

    def finish(self):
        if self.current:
            self.measure()
            self.history.append(self.current)
            self.last_path = self.trail()
        self.current = None
        self.stable = 0
        self.points.clear()

    def observe(self, action, state):
        t, _, vx, vy, w, v, side, yaw = action
        m = self.current
        if m and (m["end"] != t or m["v"] != v or m["w"] != yaw or side):
            self.finish()
        if not (v and yaw) or side:
            return
        if self.current is None:
            self.current = dict(
                start=t, v=float(v), w=float(yaw), nominal=float(abs(v / yaw))
            )
        self.current = {**self.current, "end": t + 20}
        if max(abs(vx - v), abs(vy), abs(w - yaw)) > 1e-9:
            self.points.clear()
            self.stable = 0
        else:
            self.stable += 1
            if self.stable > 30:
                self.points.append((state[0], state[1], state[-1]))
        self.measure()
