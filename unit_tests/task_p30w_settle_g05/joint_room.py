"""Allocate a scalar drift correction before the existing differential. Simulation only."""

import numpy as np
from unittest.mock import patch
from core_v03.controller import SIDE, TRACK, ROLL, DT, MID, YAW_CAP, _smooth
from core_v01.controller import LIMBS
from reverse import WHEEL_LIMIT
from settle import ROOM
from review import check, close
import approach_waypoint as point

FIX = "entry_room"


def correction(wz, measured, age, err):
    check(np.isfinite([wz, measured, age, err]).all(), "invalid yaw observation")
    heading = err + DT * (wz - measured)
    gain = _smooth(age - 1) * _smooth((-wz - MID) / (YAW_CAP - MID))
    return -SIDE * TRACK * ROLL * gain * 1.8 * heading


def adjusted(pre, post, e):
    check(
        all(
            isinstance(x, np.ndarray) and x.shape == (4,) and np.isfinite(x).all()
            for x in (pre, post, e)
        ),
        "wheel data",
    )
    if max(abs(post + e)) < WHEEL_LIMIT:
        return post
    beta = (post - pre)[0]
    close(post - pre, np.full(4, beta), "not a common update")
    if max(abs(pre + e)) >= WHEEL_LIMIT:
        return post
    d = np.sign(beta)
    allowed = max(0.0, ROOM - max(d * (pre + e)))
    result = pre + d * min(allowed, abs(beta))
    check(
        max(abs(result + e)) < WHEEL_LIMIT and max(abs(result)) < WHEEL_LIMIT,
        "no wheel margin",
    )
    close(np.diff(result + e), np.diff(post + e), "differential changed")
    return result


class JointRoom(point.Valve):
    def reset(self):
        super().reset()
        self.joint_events = []
        self.motion_index = -1

    def step(self, omega, gravity, q, dq, command, mode="walk"):
        if self.motion_index >= 0 or command[2]:
            self.motion_index += 1
        return super().step(omega, gravity, q, dq, command, mode)

    def _balance(self, u, omega, gravity, q, dq, f, wz, theta, blend):
        active = self.active and not self.rested
        if active:
            before = u[12:, 1].copy()
        super()._balance(u, omega, gravity, q, dq, f, wz, theta, blend)
        if not active:
            return
        demand = correction(wz, omega[2], self.age, self.heading_error)
        post = u[12:, 1]
        if max(abs(post + demand)) < WHEEL_LIMIT:
            return
        actual = adjusted(before, post, demand)
        self.joint_events.append(
            (
                self.motion_index,
                before,
                post.copy(),
                demand,
                actual.copy(),
                actual is not post,
            )
        )
        post[:] = actual


def observe(key):
    class Capture(JointRoom):
        def reset(self):
            super().reset()
            logs.append(self.joint_events)

    logs = []
    with patch.object(point, "Valve", Capture):
        d, r = point.trial(("horizon", key))
    events = []
    for t, pre, post, e, result, changed in logs[-1]:
        idx = int(np.argmax(abs(post + e)))
        events.append(
            dict(
                tick=t,
                limb=LIMBS[idx],
                changed=int(changed),
                before=float(pre[idx]),
                bias=float(post[idx] - pre[idx]),
                differential=float(e[idx]),
                raw=float((post + e)[idx]),
                new_bias=float(result[idx] - pre[idx]),
                after=float((result + e)[idx]),
                sent=float(d["mit"][t, 12 + idx, 1]),
            )
        )
    changed = [v for v in events if v["changed"]]
    r.update(
        version=FIX,
        requests_joint=len(events),
        projections_joint=len(changed),
        initial_fix=changed[0]["tick"] if changed else -1,
        max_raw_joint=max((abs(x["raw"]) for x in events), default=0.0),
        max_common_loss=max(
            (abs(x["new_bias"] - x["bias"]) for x in events), default=0.0
        ),
    )
    return d, r, events


def trial(job):
    method, key = job
    check(method == FIX, "unknown controller")
    d, r, _ = observe(key)
    return d, r
