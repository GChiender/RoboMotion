"""Counterfactual wheel corrections with the same five actor frames. No parameter fitting."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys
import numpy as np
from core_v03.controller import TRACK, ROLL, SIDE
from objective import run_motion, contract, World, Overlay, PARAM, LIMIT, SLEW
from preflight import frozen
from review import ROOT, BASE, check, rows, close, select
from delay_check import CONDITIONS, delays
from measure import tl

LAW = ("zero", "single", "four")
SIGMA = PARAM["sigma"]


def encode(o, g, v):
    return np.r_[np.array(o) * 0.25, g, v].astype(np.float32)


def tracking(x, n):
    # Last four measured yaw rates correspond to the four commands sent one tick earlier.
    a = np.asarray(x, float)
    check(
        a.shape[-2:] == (5, 7) and n in (1, 4) and np.isfinite(a).all(),
        "missing five samples",
    )
    g = a[..., 3:6]
    check(
        (abs(np.linalg.norm(g, axis=-1) - 1) < 1.0e-3).all()
        and (g[..., 2] < -0.65).all(),
        "bad pose",
    )
    o = a[..., -n:, 1:3] * 4.0
    p = g[..., -n:, 1:3]
    psi = -(o * p).sum(-1) / (p**2).sum(-1)
    return (a[..., -n - 1 : -1, -1] - psi).mean(-1)


def command(x, law):
    check(law in LAW, "unknown feedback")
    e = tracking(x, 4 if law == "four" else 1)
    out = np.zeros((*e.shape, 16))
    if law != "zero":
        gain = np.tanh(SIGMA)
        diff = np.clip(e * TRACK * ROLL / LIMIT[12], -gain, gain)
        out[..., 12:] = -SIDE * np.arctanh(diff)[..., None]
    return out


def projection_check(raw, applied):
    check(raw.shape == applied.shape and raw.shape[-2:] == (18, 16), "active window")
    check(
        not raw[..., :12].any() and np.max(np.abs(raw)) <= SIGMA + 1.0e-12,
        "wrong action",
    )
    prev = np.zeros_like(applied[..., :1, :])
    result = []
    for k in range(18):
        v = raw[..., k : k + 1, :]
        prev = prev + np.clip(LIMIT * np.tanh(v) - prev, -SLEW, SLEW)
        result.append(prev)
    close(np.concatenate(result, axis=-2), applied, "different projection")


class SensorTest(Overlay):
    def reset(self):
        super().reset()
        self.sensed = deque(maxlen=5)
        self.listener = None
        self.law = None

    def step(self, omega, gravity, q, dq, request, mode="walk"):
        self.sensed.append(encode(omega, gravity, request[2]))
        active = self.pending_action is not None
        if active and self.law:
            check(not self.pending_action.any() and mode == "walk", "unexpected action")
            frames = np.stack(self.sensed)
            raw = command(frames, self.law)
            self.request(raw)
        y = super().step(omega, gravity, q, dq, request, mode)
        if active and self.law:
            self.listener(frames, raw, self.delta.copy())
        return y


def trial(job):
    label, i, c, mu = job
    seq = contract.shape(contract.source(c))
    world = contract.design.cd.physical(World(delays_ms=delays(label)), mu)
    world.controller = SensorTest(world.joint_range, enabled=True)
    world.reset()
    for _ in range(65):
        world.step(contract.design.ZERO, "stand")
    for z in seq[:-93]:
        u = world.step((0.0, 0.0, z))
        check(
            not world.saturation.any()
            and max(abs(u[12:, 1])) < 15
            and max(abs(world.controller.pre)) < 15,
            "prefix",
        )
    out = []
    sensor = []
    act = []
    change = []
    for law in LAW:
        feed = []
        world.controller.law = law

        def log(frames, raw, applied):
            feed.append((frames, raw, applied))

        world.controller.listener = log
        r = run_motion(world, seq[-93:], np.zeros((18, 16)))
        check(
            len(feed) == 18 and r["issue"] == 0,
            "interrupted " + label + " " + str((i, mu, law)),
        )
        trace, raw, applied = [np.array(v) for v in zip(*feed, strict=True)]
        projection_check(raw, applied)
        np.testing.assert_array_equal(trace[:, -1, -1], seq[-93:-75].astype(np.float32))
        if law == "zero":
            check(not raw.any() and not applied.any(), "zero differed")
        else:
            np.testing.assert_array_equal(trace[0], sensor[0][0])
        again = 0
        if label == "nominal" and law != "zero":
            world.controller.law = None
            world.controller.listener = None
            repeated = run_motion(world, seq[-93:], raw)
            check(r == repeated, "closed loop not reproduced")
            again = 1
        sensor.append(trace)
        act.append(raw)
        change.append(applied)
        out.append(
            dict(
                label=label,
                case=i,
                mu=mu,
                law=law,
                history=c["history"],
                rate=c["rate"],
                gap=c["gap"],
                replayed=again,
                sha=sha256(
                    trace.tobytes() + raw.tobytes() + applied.tobytes()
                ).hexdigest(),
                **r,
            )
        )
    return out, sensor, act, change


def run(folder, n, labels):
    folder.mkdir(exist_ok=False, parents=True)
    original = frozen()
    with ProcessPoolExecutor(n) as exe:
        for label in labels:
            jobs = [(label, *r) for r in original]
            logs = list(exe.map(trial, jobs))
            summary, files, raw, applied = map(list, zip(*logs, strict=True))
            full = [r for block in summary for r in block]
            tl.table(folder / (label + ".csv"), full)
            np.savez_compressed(
                folder / (label + ".npz"), sensor=files, raw=raw, applied=applied
            )
            print(
                label,
                len(logs),
                sum(v["replayed"] for v in full),
                [
                    float(
                        np.mean(
                            [abs(r["final"] - r["goal"]) for r in full if r["law"] == x]
                        )
                    )
                    for x in LAW
                ],
                flush=True,
            )


if __name__ == "__main__":
    run(ROOT / sys.argv[1], int(sys.argv[2]), sys.argv[3:] or CONDITIONS)
