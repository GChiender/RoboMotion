"""Compare recorded requests and contact histories from the same physical initial state."""

from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import numpy as np
from fixed_cases import tl, warm, schedule, HERE as PRIOR, metrics
from torque.substeps import trace, summary, MS, PERIOD
from check_grid import warm as warm_new
from trials import cases


def stats(normal):
    f = normal[:, 2]
    return dict(
        peak=float(f.max()),
        peak_ms=float(MS * f.argmax()),
        peak20=float(np.max(np.convolve(f, np.ones(PERIOD) / PERIOD, "valid"))),
        zero_ms=MS
        * max(
            (sum(1 for _ in seq) for zero, seq in groupby(f == 0) if zero), default=0
        ),
        impulse=f.sum() * 0.0005,
        all_max=float(normal.max()),
        **{k: max(normal[:, i]) for i, k in enumerate(["FL", "FR", "RL", "RR"])},
    )


def trial(key):
    key, out_dir, cls, label = key
    sh, mu, r, n, g, s, m = key
    before, after, stand = schedule(sh, r, n, g, s, m)
    out = []
    for name in ("forecast", label):
        w = (
            warm("forecast", mu, before)
            if name == "forecast"
            else warm_new(mu, before, cls)
        )
        assert not w.saturation.sum()
        state = [
            w.data.qpos.copy(),
            w.data.qvel.copy(),
            w.active.copy(),
            w.gyro.copy(),
            w.dq_sample.copy(),
            w.q_sample.copy(),
            w.mit.copy(),
        ]
        if name == "forecast":
            old = state
        else:
            for a, b in zip(old, state):
                np.testing.assert_array_equal(a, b)
        v0 = w.controller.velocity[2]
        still = w.controller.quiet_frames
        status, d, raw = trace(w, after, len(after), stand)
        ticks = len(d["cmd"])
        ok = status == "complete"
        np.testing.assert_array_equal(d["cmd"][:, 2], after[:ticks])
        # Check every accepted speed, including the interval after the old refusal.
        accepted = []
        v = v0
        for z in after[:ticks]:
            v += np.clip(z - v, -0.1, 0.1)
            accepted.append(v)
        np.testing.assert_array_equal(d["accepted"][:, 2], accepted)
        if name == "forecast":
            old_v = np.asarray(accepted)
            if g in (36, 39):
                with np.load(PRIOR / "forecast" / f"forecast_{sh}.npz") as ref:
                    for k in d:
                        np.testing.assert_array_equal(d[k], ref[k])
        else:
            np.testing.assert_array_equal(old_v, d["accepted"][: len(old_v), 2])
        end = (
            np.degrees(np.median(np.unwrap(d["yaw"])[-25:]) - d["yaw"][0])
            if ok
            else None
        )
        target = np.degrees(0.02 * sum(after))
        speed, omega = [
            np.linalg.norm(vv, axis=1).max()
            for vv in np.split(
                np.vstack((d["vel"][-25:], d["last_vel"][:6])), 2, axis=1
            )
        ]
        f = raw["normal"]
        namepath = f"{sh}_{g:02d}_{name}.npz"
        np.savez_compressed(
            out_dir / namepath,
            **d,
            before=before,
            after=after,
            normal=f,
            margin=raw["margin"],
            demand=raw["demand"],
        )
        head = stats(f[: 24 * PERIOD])
        drive = summary(raw, 0, len(f))
        assert drive["clips"] == w.saturation.sum()
        out.append(
            dict(
                shape=sh,
                pause=g,
                branch=name,
                outcome=status,
                refusal_ms=None if ok else 20 * ticks,
                quiet=still,
                initial_wz=v0,
                initial_gyro=state[3][2],
                target=target,
                accepted=np.degrees(0.02 * sum(accepted)) if ok else None,
                angle=end,
                error=end - target if ok else None,
                max_v500=speed if ok else None,
                max_w500=omega if ok else None,
                quiet500=int(speed < 0.03 and omega < 0.06) if ok else None,
                **metrics(d, 0, len(after)),
                min_nm=drive["min_margin_nm"],
                axis=drive["min_margin_axis"],
                **{"early_" + k: v for k, v in head.items()},
                **stats(f),
                record=namepath,
            )
        )
    return out


def pairs(out_dir, cls, label):
    out_dir.mkdir(exist_ok=False)
    jobs = [(key, out_dir, cls, label) for key in cases("focus")]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = [v for pair in ex.map(trial, jobs) for v in pair]
    tl.table(out_dir / "paired.csv", rows)
    print(
        "paired",
        len(rows) // 2,
        "original failures",
        sum(v["branch"] == "forecast" and v["outcome"] != "complete" for v in rows),
        "new stable500",
        sum(v["branch"] == label and v["quiet500"] == 1 for v in rows),
        flush=True,
    )


if __name__ == "__main__":
    from transition import Transition

    pairs(Path(sys.argv[1]), Transition, "transition")
