"""Paired simulation with physical-step forces, IMU, drive and true motion reports."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import numpy as np
from fixed_cases import schedule, tl, metrics
from torque.substeps import trace, PERIOD, MS, summary
from trials import cases
from check_grid import warm
from brake_contact import BrakeContact
from joined import Joined as Integrated

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "task_p30w_short_g05"
WINDOW = 24 * PERIOD


def focus_cases():
    return cases("focus") + [
        ("step", mu, r, 150, 1, -1, 150)
        for mu, r in product((0.5, 0.7, 0.9), (-1.3, 1.3))
    ]


def loads(f):
    out = {}
    for i, name in enumerate(("fl", "fr", "rl", "rr")):
        v = f[:, i]
        peak = v.argmax()
        prev = np.flatnonzero(v[:peak] > 0)
        out.update(
            {
                name + "_n": v[peak],
                name + "_ms": MS * peak,
                name + "_20n": np.max(
                    np.convolve(v, np.ones(PERIOD) / PERIOD, "valid")
                ),
                name + "_ns": sum(v) * MS * 0.001,
                name + "_before_zero_ms": (peak - (prev[-1] + 1 if len(prev) else 0))
                * MS,
            }
        )
    return dict(**out, all_n=f.max())


def simulate_pair(job):
    path, k = job
    sh, mu, r, n, g, sign, m = k
    group = ("direct" if sh == "step" else "shaped") if sign > 0 else "reversal"
    if g >= 30:
        group = "quiet"
    before, after, stand = schedule(sh, r, n, g, sign, m)
    result = []
    for name, cls in [("brake_contact", BrakeContact), ("integrated", Integrated)]:
        w = warm(mu, before, cls)
        v = w.controller.velocity[2]
        expected = []
        for z in after:
            v += np.clip(z - v, -0.1, 0.1)
            expected.append(v)
        begin = [
            w.data.qpos.copy(),
            w.data.qvel.copy(),
            w.active.copy(),
            w.gyro.copy(),
            w.dq_sample.copy(),
            w.q_sample.copy(),
            w.mit.copy(),
            np.array(expected),
        ]
        if name == "brake_contact":
            prev = begin
        else:
            for a, b in zip(prev, begin, strict=True):
                np.testing.assert_array_equal(a, b)
        phys = []

        def log(model, d):
            phys.append(d.qvel[:6].copy())

        w.contact_callback = log
        outcome, d, drive = trace(w, after, len(after), stand)
        assert outcome == "complete"
        np.testing.assert_array_equal(d["cmd"][:, 2], after)
        np.testing.assert_array_equal(d["accepted"][:, 2], expected)
        if name == "brake_contact" and sign == 1:
            with np.load(
                OLD / "brake/focus" / f"{sh}_{g:02d}_brake_contact.npz"
            ) as ref:
                for field in d:
                    np.testing.assert_array_equal(d[field], ref[field])
                np.testing.assert_array_equal(drive["normal"], ref["normal"])
        y = np.unwrap(d["yaw"])
        end = np.degrees(np.median(y[-25:]) - y[0])
        target = np.degrees(0.02 * sum(after))
        accepted = np.degrees(0.02 * sum(expected))
        off = np.flatnonzero(after)[-1] + 1
        xy = np.vstack([d["pos"][:, :2], d["last_pose"][:2]]) - d["pos"][0, :2]
        cs, sn = np.cos(y[0]), np.sin(y[0])
        vec = xy @ np.array([[cs, -sn], [sn, cs]])
        distance = np.linalg.norm(vec, axis=1)
        peak = distance.argmax()
        phys = np.stack(phys)
        assert len(phys) == len(after) * 40
        speed, rate = [
            np.linalg.norm(z, axis=1).max() for z in np.split(phys[-1000:], 2, axis=1)
        ]
        f = drive["normal"]
        sub = summary(drive, 0, len(f))
        fn = f"{group}_{sh}_{mu}_{r}_{g}_{name}.npz"
        np.savez_compressed(
            path / fn,
            **d,
            before=before,
            after=after,
            normal=f,
            phys=phys,
            margin=drive["margin"],
            demand=drive["demand"],
        )
        out = dict(
            group=group,
            branch=name,
            shape=sh,
            rate=r,
            pause=g,
            mu=mu,
            sign=sign,
            target=target,
            accepted=accepted,
            end=end,
            error=end - target,
            tracking=end - accepted,
            release=np.degrees(y[off] - y[0]),
            tail=end - np.degrees(y[off] - y[0]),
            peak_ms=peak * 20,
            peak_x=vec[peak, 0],
            peak_y=vec[peak, 1],
            median_last_m=np.median(distance[-26:-1]),
            speed500=speed,
            omega500=rate,
            quiet500=int(speed < 0.03 and rate < 0.06),
            gyro_peak=max(abs(d["gyro"][:, 2])),
            phys_peak=max(abs(phys[:, 5])),
            above_1p3_ms=(abs(phys[:, 5]) > 1.3).sum() * MS,
            active_mean=np.degrees(y[off] - y[0]) / (off * 0.02),
            min_nm=sub["min_margin_nm"],
            axis=sub["min_margin_axis"],
            wheel_peak=abs(d["mit"][:, 12:, 1]).max(),
            **metrics(d, 0, len(after)),
            **{"early_" + k: v for k, v in loads(f[:WINDOW]).items()},
            **loads(f),
            record=fn,
        )
        result.append(out)
    return result


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=9) as pool:
        rr = [
            r
            for group in pool.map(simulate_pair, [(out, k) for k in focus_cases()])
            for r in group
        ]
    tl.table(out / "paired.csv", rr)
    for g in ("direct", "shaped", "quiet", "reversal"):
        for b in ("brake_contact", "integrated"):
            a = [r for r in rr if (r["group"], r["branch"]) == (g, b)]
            print(
                g,
                b,
                len(a),
                sum(r["quiet500"] for r in a),
                np.round(
                    [
                        max(abs(v[k]) for v in a)
                        for k in [
                            "error",
                            "early_rl_n",
                            "early_rl_20n",
                            "rl_n",
                            "peak_xy_m",
                            "drift_m",
                            "gyro_peak",
                            "phys_peak",
                        ]
                    ],
                    4,
                ),
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
