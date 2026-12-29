"""Read-only joint and support taps; actual actuator queue and delayed IMU."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import numpy as np, sys
from measure import (
    sim,
    angle,
    straight,
    Limited,
    AimPlan,
    Contact,
    Plan,
    Profile,
    Direct,
    tl,
)
from core_v01.controller import REF, FORE, SIDE
from contact_diag import Interval, FIELDS
from check_grid import warm

ORIGINAL = sim.Recorder


class Tap(ORIGINAL):
    current = None

    def __init__(self, w, ticks):
        super().__init__(w, ticks)
        self.meta = []
        self.joints = []
        Tap.current = self

    def tick(self, z, stand=False):
        w = self.w
        c = w.controller
        self.joints.append(np.r_[w.q_sample, w.dq_sample, w.active[:12, 0]])
        super().tick(z, stand)
        self.meta.append(
            [
                c.phase,
                c.age,
                c.angle,
                c.blend,
                c.scale,
                c.integral,
                c.anchor,
                c.slow_mix,
                c.high_rate,
                c.active,
                c.quiet_frames,
                getattr(c, "weight", 0.0),
            ]
        )

    def finish(self):
        return dict(
            **super().finish(), joint=np.array(self.joints), meta=np.array(self.meta)
        )


def investigate(job):
    label, key, out, version = job
    if version == "final":
        from pressure import RawTurn
        from settled_spin import paired, Settled

        cls, plan = paired()
        replay_cls = Settled
        direct_cls = RawTurn
    elif version in ("old", "early"):
        cls, plan = (Limited, AimPlan) if version == "old" else (Profile, Plan)
        replay_cls = cls
        direct_cls = Contact if version == "old" else Direct
    else:
        raise ValueError("select old, early or final")
    sim.Recorder = Tap
    try:
        if key[0] in ("angle", "both"):
            s = angle(key, cls, plan)
            j = round(s["first_s"] / 0.02) + 1
            off = j + round(s["active_s"] / 0.02)
        else:
            s = straight(key, direct_cls)
            j = key[3] + key[4]
            off = j + key[6]
        tap = Tap.current
    finally:
        sim.Recorder = ORIGINAL
        Tap.current = None
    d = tap.finish()
    post = len(d["request"])
    y = np.degrees(np.unwrap(d["yaw"]))
    begin = j if key[0] == "step" else off
    mu = key[1]
    w = warm(mu, [], direct_cls if key[0] == "step" else replay_cls)
    log = []
    raw = []
    for k, z in enumerate(d["request"]):
        active = -25 <= k - begin < 80
        if active:
            rec = Interval(w, mu)
            velocity = w.data.qvel.copy()

            def get(m, data):
                rec.add(m, data, velocity)
                velocity[:] = data.qvel

            w.contact_callback = get
        w.step([0.0, 0.0, z], "stand" if k >= off else "walk")
        if active:
            w.contact_callback = None
            diag, by_wheel, b = rec.finish(w)
            raw.append(b)
            f = b[:, :, 2]
            h = d["joint"][k, :4] - REF
            u = d["mit"][k, :4, 0] - REF
            sl = d["body"][k * 40 : (k + 1) * 40]
            log.append(
                dict(
                    tick=k - begin,
                    ms=(k - begin) * 20,
                    angle=y[k] - y[begin],
                    gyro=d["gyro"][k, 2],
                    wz=sl[-1, 5],
                    z=d["pos"][k, 2],
                    raw=z,
                    accepted=d["accepted"][k],
                    phase=d["meta"][k, 0],
                    blend=d["meta"][k, 3],
                    scale=d["meta"][k, 4],
                    integ=d["meta"][k, 5],
                    hip_q=FORE @ h / 4,
                    hip_ref=FORE @ u / 4,
                    hip_e=FORE @ (u - h) / 4,
                    wheel=-SIDE @ d["mit"][k, 12:, 1] / 4,
                    dq=-SIDE @ d["joint"][k, 28:32] / 4,
                    pre=abs(d["pre"][k]).max(),
                    max_wheel=abs(d["mit"][k, 12:, 1]).max(),
                    fl=f[:, 0].mean(),
                    fr=f[:, 1].mean(),
                    rl=f[:, 2].mean(),
                    rr=f[:, 3].mean(),
                    rl_max=f[:, 2].max(),
                    support=rec.min_support,
                    **{n: rec.total[:, i].sum() for i, n in enumerate(FIELDS)},
                )
            )
        np.testing.assert_array_equal(w.mit, d["mit"][k])
    data = np.concatenate(raw)
    np.savez_compressed(
        out / (label + ".npz"), **d, start=j, off=off, tap_start=begin - 25, forces=data
    )
    tl.table(out / (label + ".csv"), log)
    return dict(
        name=label,
        error=s["error"],
        peak=s["rl_n"],
        pre=s["pre"],
        clips=s["clips"],
        wheel=s["wheel"],
        quiet=s["quiet500"],
    )


CASES = [
    ("rebound", ("angle", 0.9, 1.3, 150, 175)),
    ("near", ("angle", 0.9, 1.3, 150, 75)),
    ("mirror", ("angle", 0.9, -1.3, 150, 175)),
    ("room", ("both", 0.5, -1.3, 161, 50)),
    ("direct", ("step", 0.9, -1.3, 150, 2, 1, 150)),
]
if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    with ProcessPoolExecutor(5) as p:
        results = list(
            p.map(investigate, [(n, key, out, sys.argv[2]) for n, key in CASES])
        )
    tl.table(out / "cases.csv", results)
    print(results)
