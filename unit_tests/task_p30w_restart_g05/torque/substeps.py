"""Read-only post-step tap on the original delayed P30W drive.

Time is the *start* of the 0.5 ms Euler step relative to the second request.
MuJoCo has advanced qpos/qvel at the tap, but ctrl and contact forces still
describe the step just taken. Store the previous endpoint for exact PD replay.
"""

from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from core_v01.controller import LIMBS, NAMES
from restart_map import shaped
from support_runs import HERE, ZERO, Candidate, CONFIG, World, cd, simulate, tl

PERIOD = 40
MS = 0.5
LH = NAMES.index("RL_calf_joint")
WINDOW = 24


class DriveTap:
    def __init__(self, world, ticks):
        self.w = world
        m = world.model
        tl.need(
            m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
            and m.opt.timestep * 1000 == MS
            and world.period == PERIOD
            and tuple(world.names) == NAMES,
            "unexpected plant clock, solver or joint order",
        )
        self.wheels = cd.map_geom(m)
        self.floor = m.geom("floor").id
        self.mu = float(m.geom_friction[next(iter(self.wheels)), 0])
        self.force = np.empty(6)
        n = ticks * PERIOD
        self.q = np.empty((n + 1, len(NAMES)))
        self.dq = np.empty_like(self.q)
        self.active = np.empty((n, len(NAMES), 6))
        self.ctrl = np.empty((n, len(NAMES)))
        self.fz = np.zeros((n, 4))
        self.load = np.zeros((ticks, 4))
        self.start = world.tick
        self.previous = world.contact_callback
        self.q[0] = world.data.qpos[world.qi]
        self.dq[0] = world.data.qvel[world.vi]
        self.count = 0

    def __call__(self, m, d):
        w, i = self.w, self.count
        tl.need(w.tick == self.start + i + 1, "missing substep")
        self.active[i] = w.active
        self.ctrl[i] = d.ctrl[w.ai]
        tl.need(np.array_equal(d.qfrc_actuator[w.vi], self.ctrl[i]), "actuator torque")
        self.q[i + 1] = d.qpos[w.qi]
        self.dq[i + 1] = d.qvel[w.vi]
        for j in range(d.ncon):
            con = d.contact[j]
            if con.efc_address < 0:
                continue
            a, b = con.geom
            g = a if b == self.floor else b
            tl.need(
                self.floor in (a, b)
                and g in self.wheels
                and con.friction[0] == self.mu,
                "unexpected contact",
            )
            mj.mj_contactForce(m, d, j, self.force)
            k = self.wheels[g][0]
            self.fz[i, k] += self.force[0]
            # Preserve the summation order of support_runs.simulate exactly.
            self.load[i // PERIOD, k] += self.force[0] / PERIOD
        self.count += 1
        if self.previous is not None:
            self.previous(m, d)

    def finish(self, data):
        ticks = len(data["cmd"])
        n = ticks * PERIOD
        tl.need(n == self.count, "incomplete drive observations")
        q, dq, active = self.q[:n], self.dq[:n], self.active[:n]
        target, speed, ff, kp, kd, cap = np.moveaxis(active, 2, 0)
        p, d = kp * (target - q), kd * (speed - dq)
        demand = ff + p + d
        margin = cap - np.abs(demand)
        np.testing.assert_array_equal(np.clip(demand, -cap, cap), self.ctrl[:n])
        counts = (margin < 0).reshape(ticks, PERIOD, len(NAMES)).sum(axis=1)
        np.testing.assert_array_equal(counts, data["clips"])
        data["load"] = self.load[:ticks]
        return dict(
            q=q,
            dq=dq,
            active=active,
            demand=demand,
            sent=self.ctrl[:n],
            margin=margin,
            normal=self.fz[:n],
        )


def trace(w, after, ticks, stand_from):
    v = np.asarray(after, float)
    tl.need(
        v.ndim == 1 and 0 < ticks <= len(v) and np.isfinite(v[:ticks]).all(),
        "require a finite yaw command for each tick",
    )
    tap = DriveTap(w, ticks)
    cmd = np.zeros((ticks, 3))
    cmd[:, 2] = v[:ticks]
    w.contact_callback = tap
    try:
        # Own the contact callback. No copied integrator, queue or controller.
        status, data = simulate(w, cmd, tap.mu, measure=False, stand_from=stand_from)
    finally:
        w.contact_callback = tap.previous
    return status, data, tap.finish(data)


def loads(z):
    fl, fr, rl, rr = z
    return dict(
        FL_N=fl,
        FR_N=fr,
        RL_N=rl,
        RR_N=rr,
        left_N=fl + rl,
        right_N=fr + rr,
        front_N=fl + fr,
        rear_N=rl + rr,
    )


def summary(raw, begin, end):
    margin = raw["margin"][begin:end]
    rows, cols = np.nonzero(margin < 0)
    i, j = np.unravel_index(np.argmin(margin), margin.shape)
    k = int(np.argmin(margin[:, LH]))
    peak = begin + int(np.argmax(np.abs(raw["demand"][begin:end, LH])))
    first = int(rows[0]) + begin if len(rows) else None
    axis = int(cols[0]) if len(rows) else None
    return dict(
        ticks=(end - begin) // PERIOD,
        substeps=end - begin,
        clips=len(rows),
        first_clip_axis=NAMES[axis] if len(rows) else None,
        first_clip_ms=first * MS if len(rows) else None,
        first_demand_nm=float(raw["demand"][first, axis]) if len(rows) else None,
        first_sent_nm=float(raw["sent"][first, axis]) if len(rows) else None,
        min_margin_nm=float(margin[i, j]),
        min_margin_axis=NAMES[j],
        min_margin_ms=(begin + int(i)) * MS,
        lh_calf_min_margin_nm=float(margin[k, LH]),
        lh_calf_min_ms=(begin + k) * MS,
        lh_calf_peak_demand_nm=float(raw["demand"][peak, LH]),
        lh_calf_sent_at_peak_nm=float(raw["sent"][peak, LH]),
        lh_calf_clips=int(np.count_nonzero(cols == LH)),
    )


def sample(raw, data, i):
    tick, sub = divmod(i, PERIOD)
    margin = raw["margin"][i]
    hit = np.flatnonzero(margin < 0)
    q, dq = raw["q"][i, LH], raw["dq"][i, LH]
    target, speed, ff, kp, kd, cap = raw["active"][i, LH]
    return dict(
        t_ms=i * MS,
        tick=tick,
        substep=sub,
        cmd_wz=data["cmd"][tick, 2],
        accepted_wz=data["accepted"][tick, 2],
        **loads(raw["normal"][i]),
        clips=len(hit),
        clip_axes="|".join(NAMES[j] for j in hit),
        min_margin_axis=NAMES[margin.argmin()],
        min_margin_nm=margin.min(),
        lh_calf_q_rad=q,
        lh_calf_dq_rad_s=dq,
        lh_calf_target_rad=target,
        lh_calf_p_nm=kp * (target - q),
        lh_calf_d_nm=kd * (speed - dq),
        lh_calf_ff_nm=ff,
        lh_calf_demand_nm=raw["demand"][i, LH],
        lh_calf_cap_nm=cap,
        lh_calf_sent_nm=raw["sent"][i, LH],
        lh_calf_margin_nm=margin[LH],
    )


def outputs(path):
    path = Path(path)
    return (
        path,
        path.with_name(path.stem + "_ticks.csv"),
        path.with_name(path.stem + "_raw.npz"),
    )


def write(path, data, raw, ticks):
    path, tick_file, raw_file = outputs(path)
    n = ticks * PERIOD
    tl.need(0 < n <= len(raw["q"]), "incomplete window")
    rows = [sample(raw, data, i) for i in range(n)]
    tl.table(path, rows)
    bins = []
    for k in range(ticks):
        i, j = k * PERIOD, (k + 1) * PERIOD
        bins.append(
            dict(
                t_ms=i * MS,
                tick=k,
                cmd_wz=data["cmd"][k, 2],
                accepted_wz=data["accepted"][k, 2],
                **loads(data["load"][k]),
                **summary(raw, i, j),
                lh_calf_peak_sent_abs_nm=np.abs(raw["sent"][i:j, LH]).max(),
            )
        )
    tl.table(tick_file, bins)
    # Raw arrays include all observed substeps, even for longer archive replays.
    with raw_file.open("xb") as out:
        np.savez_compressed(
            out,
            **raw,
            names=NAMES,
            limbs=LIMBS,
            dt_ms=MS,
            period=PERIOD,
            requested=data["mit"],
            cmd=data["cmd"],
            accepted=data["accepted"],
        )
    return summary(raw, 0, n)


def measure(world, after, path, *, ticks=WINDOW, stand_from=None):
    """Advance a warmed Candidate World by ticks. Pass a copy to keep a fork.

    after is 1D yaw in rad/s. Output paths must be unused. The caller receives
    the 0-based, half-open [0, ticks*20 ms) window summary. No reset or warmup.
    """
    for dest in outputs(path):
        if dest.exists():
            raise FileExistsError(dest)
    status, data, raw = trace(world, after, ticks, stand_from)
    tl.need(status == "complete", f"window interrupted: {status}")
    return write(path, data, raw, ticks)


def replay(out, shape):
    """Execute the full frozen carrier failure, with a separate 480 ms table."""
    if shape == "step":
        gap, stand = 36, 150
        before = np.r_[np.full(150, -1.3), np.zeros(gap)]
        after = np.r_[np.full(150, -1.3), np.zeros(75)]
    else:
        tl.need(shape == "smooth", "unknown failure")
        gap, stand = 39, None
        v, j, _ = shaped(-1.3, 1, 250, 250, gap)
        before, after = v[:j], v[j:]
    w = cd.physical(World(controller=Candidate(**CONFIG["carrier"])), 0.9)
    for _ in range(65):
        w.step(ZERO, "stand")
    for v in before:
        w.step((0.0, 0.0, v))
    tl.need(not w.saturation.any(), "unexpected clip before restart")
    status, data, raw = trace(w, after, len(after), stand)
    tl.need(status == "attitude_reject", "missing carrier refusal")
    src = HERE / "carrier_scan/lead_check" / f"{shape}_carrier_as_is.npz"
    digest = tl.digest(src)
    tl.need(
        digest == tl.digest(src.parents[1] / "failure" / src.name), "archive mismatch"
    )
    actual = dict(data, before=before, after=after)
    with np.load(src, allow_pickle=False) as archive:
        tl.need(set(actual) == set(archive.files), "changed source fields")
        for field, value in actual.items():
            np.testing.assert_array_equal(
                value, archive[field], strict=True, err_msg=field
            )
    early = write(out / f"{shape}.csv", data, raw, WINDOW)
    full = summary(raw, 0, len(raw["margin"]))
    i, j = np.argwhere(raw["margin"] < 0)[0]
    target, speed, ff, kp, kd, cap = raw["active"][i, j]
    first = dict(
        shape=shape,
        pause=gap,
        t_ms=i * MS,
        axis=NAMES[j],
        p_nm=kp * (target - raw["q"][i, j]),
        d_nm=kd * (speed - raw["dq"][i, j]),
        ff_nm=ff,
        demand_nm=raw["demand"][i, j],
        cap_nm=cap,
        sent_nm=raw["sent"][i, j],
        margin_nm=raw["margin"][i, j],
        **loads(raw["normal"][i]),
    )
    result = dict(
        shape=shape,
        pause=gap,
        status=status,
        refusal_ms=full["ticks"] * 20,
        verified_fields=len(actual),
        source_sha256=digest,
        **{"early_" + key: val for key, val in early.items()},
        **{"full_" + key: val for key, val in full.items()},
    )
    return result, first


if __name__ == "__main__":
    output = Path(sys.argv[1])
    results, events = zip(*(replay(output, shape) for shape in ("step", "smooth")))
    tl.table(output / "summary.csv", results)
    tl.table(output / "first_clip.csv", events)
    for result in results:
        print(
            result["shape"],
            result["verified_fields"],
            "arrays identical",
            result["full_substeps"],
            "substeps",
            result["full_first_clip_ms"],
            "ms",
        )
