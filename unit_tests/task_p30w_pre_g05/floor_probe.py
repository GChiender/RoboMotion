"""Diagnose a simulation rejection while keeping all inherited physical guards."""

import sys
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import mujoco as mj
import numpy as np
from core_v01.world import World
from core_v01 import real
from core_v03 import idle
from restart_contact import Guard
from restart_map import ZERO
import contact_diag as cd
import timeline as tl


class Protected(Guard, idle.Controller):
    """Use unmodified idle gating except for the explicit extra guard test."""


def fractions(z):
    fl, fr, rl, rr = z
    f = sum(z)
    return None if f == 0 else ((fl + rl - fr - rr) / f, (fl + rr - fr - rl) / f)


def build(mu):
    return cd.physical(World(controller=Protected()), mu)


def synthetic(amp, profile):
    end = 500 + (18 if profile == "smooth" else 0)
    cmd = np.r_[np.full(500, amp), np.zeros(end + 75 - 500)]
    return real.drive_filter(cmd, 1.0, 0.2) if profile == "smooth" else cmd


def monitor(w, cmd, tag, record, ref=None):
    status = "complete"
    tilt = 0.0
    clips = np.zeros(16, dtype=int)
    nlimit = 0
    first_limit = first_clip = clip_axis = limit_axis = None
    start = w.tick
    if record:
        geoms = cd.map_geom(w.model)
        fid = w.model.geom("floor").id
        f = np.empty(6)
        prev = w.saturation.copy()

        def sample(m, d):
            nonlocal first_clip, clip_axis
            if first_clip is None and not np.array_equal(prev, w.saturation):
                first_clip = (w.tick - start - 1) * 0.5
                clip_axis = tl.NAMES[tl.first(w.saturation != prev)]
            for j in range(d.ncon):
                c = d.contact[j]
                if c.efc_address < 0:
                    continue
                a, b = c.geom
                tl.need(fid in (a, b), "nonfloor")
                g = a if b == fid else b
                mj.mj_contactForce(m, d, j, f)
                normal[geoms[g][0] if g in geoms else 4] += f[0] / 40.0

        w.contact_callback = sample
    rows = []
    expire = None
    for i, u in enumerate(cmd):
        normal = np.zeros(5)
        phi = np.degrees(np.arccos(np.clip(-w.down[2], -1.0, 1.0)))
        tilt = max(tilt, phi)
        sat = w.saturation.copy()
        observed = w.gyro.copy()
        if ref is not None:
            tl.need(i <= len(ref["vel"]), "unmatched reference")
            np.testing.assert_array_equal(
                w.data.qpos, ref["pos"][i] if i < len(ref["vel"]) else ref["last_pose"]
            )
        try:
            mit = w.step((0.0, 0.0, u))
        except ValueError as exc:
            if str(exc) != "invalid mode or request" or w.down[2] <= -0.65:
                raise
            status = "attitude_reject"
            if ref is not None:
                tl.need(i == len(ref["vel"]), "rejection time changed")
            break
        if ref is not None:
            np.testing.assert_array_equal(mit, ref["mit"][i])
        if i == 0:
            expire = w.controller.offset * 360
        clipped = w.saturation - sat
        clips += clipped
        limits = abs(mit[12:, 1]) >= 15
        if np.any(limits) and first_limit is None:
            first_limit = i * 20
            limit_axis = tl.NAMES[12 + tl.first(limits)]
        if np.any(clipped) and first_clip is None:
            first_clip = i * 20
            clip_axis = tl.NAMES[tl.first(clipped)]
        nlimit += int(limits.sum())
        if record:
            shares = fractions(normal[:4])
            rows.append(
                dict(
                    id=tag,
                    ms=i * 20,
                    cmd=u,
                    accepted=w.controller.velocity[2],
                    tilt_deg=phi,
                    wx=observed[0],
                    wy=observed[1],
                    wz=observed[2],
                    left_ratio=shares[0] if shares else None,
                    diagonal_ratio=shares[1] if shares else None,
                    drift_x=w.controller.drift[0],
                    drift_y=w.controller.drift[1],
                    **dict(zip(("FL", "FR", "RL", "RR", "other"), normal, strict=True)),
                    clips=clipped.sum(),
                    **dict(
                        zip(
                            ("target_FL", "target_FR", "target_RL", "target_RR"),
                            mit[12:, 1],
                            strict=True,
                        )
                    ),
                    **{"sat_" + k: v for k, v in zip(tl.NAMES, clipped, strict=True)},
                )
            )
    w.contact_callback = None
    complete = status == "complete"
    end_speed, end_rate = (np.linalg.norm(v) for v in np.split(w.data.qvel[:6], 2))
    return dict(
        id=tag,
        offset_deg=expire,
        outcome=status,
        ticks=(w.tick - start) // 40,
        first_wheel_ms=first_limit,
        limit_axis=limit_axis,
        wheel_ticks=nlimit,
        first_clip_ms=first_clip,
        clip_axis=clip_axis,
        clips=clips.sum(),
        peak_tilt_deg=tilt,
        end_speed=end_speed if complete else None,
        end_rate=end_rate if complete else None,
        stop_ok=int(end_speed < 0.03 and end_rate < 0.06) if complete else None,
    ), rows


def pattern(setting):
    mu, amp, profile = setting
    w = build(mu)
    for _ in range(65):
        w.step(ZERO, "stand")
    info, _ = monitor(w, synthetic(amp, profile), f"{mu}_{amp}_{profile}", False)
    return dict(mu=mu, rate=amp, shape=profile, **info)


def chain(group, mu, toggle, phase, folder):
    c = group[-1]
    model = build(mu)
    model.reset(**real.observed_initial(c.d))
    s = c.on
    tag = f"{c.tag}_{mu}_{phase}_{toggle}"
    for u in c.d["u"][:s]:
        model.step(u)
    w = deepcopy(model)
    prior = dict(
        direction=w.controller.direction,
        elapsed=w.controller.elapsed,
        idle=w.controller.idle,
        prior_clips=w.saturation.sum(),
    )
    if phase != "keep":
        tl.need(
            w.controller.direction != 0
            and not w.controller.blend
            and w.controller.quiet_frames >= 10,
            "not quiet",
        )
        w.controller._forget()
        w.controller.compare = phase == "guard"
    if toggle == "no_drift":
        w.controller.stage = toggle
    ref = None
    if phase == "keep" and toggle == "full":
        path = folder / f"{group[0].tag}_{mu}_100.npz"
        with np.load(path, allow_pickle=False) as a:
            ref = {k: a[k][s:] for k in ["pos", "mit", "vel"]}
            ref["last_pose"] = a["last_pose"]
    result, rows = monitor(w, c.d["u"][s:, 2], tag, True, ref)
    for row in rows:
        i = s + row["ms"] // 20
        row.update(actual_gyro_z=c.d["imu"][i, 5], board_ns=c.d["board_ns"][i])
    return dict(
        event=c.tag,
        mu=mu,
        stage=toggle,
        phase=phase,
        raw_off_ms=(c.off - s) * 20,
        cmd_off_ms=tl.first(c.d["u"][s:, 2] == 0) * 20,
        **prior,
        **result,
    ), rows


def run(out, workers):
    _, cases = tl.load()
    params = list(
        product(
            (0.5, 0.7, 0.9), (-1.3, 1.3, -0.36, 0.36, -0.18, 0.18), ("direct", "smooth")
        )
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scans = [
            pool.submit(chain, cases[1:], mu, toggle, phase, out.parent / "pd")
            for mu, toggle, phase in product(
                (0.7, 0.9), ("full", "no_drift"), ("keep", "clear", "guard")
            )
        ]
        scans.extend(
            pool.submit(chain, cases[:1], mu, "full", "keep", out.parent / "pd")
            for mu in (0.7, 0.9)
        )
        synthetic = list(pool.map(pattern, params))
        realcases, raw = zip(*[f.result() for f in scans], strict=True)
    tl.table(out / "持续转向.csv", realcases)
    tl.table(out / "持续转向逐拍.csv", [x for rows in raw for x in rows])
    tl.table(out / "独立合成持续转向.csv", synthetic)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
