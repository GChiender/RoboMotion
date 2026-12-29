"""L1 reference and PD gain separation. C3 full, fixed-floor analytic feedback."""

from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np

import timeline as tl
import input_replay as ir
import contact_diag as cd
from core_v01 import real
from core_v01.world import World
from core_v03.idle import Controller
from restart_map import yaw


def equivalent(q, dq, kp, kd, tau):
    return q + (tau + kd * dq) / kp


def pd(row, q, v):
    return row[:, :, 3] * (row[:, :, 0] - q) - row[:, :, 4] * v


def packs(c, w):
    span = slice(c.off, c.off + tl.H)
    a = c.sim["mit"][span, :12, :6]
    b = c.d["target"][span, :12, :6]
    tl.need(
        not np.any(a[:, :, 1:3]) and not np.any(b[:, :, 1:3]),
        "leg velocity or feedforward",
    )
    q0 = c.sim["q"][span, :12]
    v0 = c.sim["dq"][span, :12]
    q1 = c.d["state"][span, :12, 0]
    v1 = c.d["state"][span, :12, 1]
    u0 = pd(a, q0, v0)
    u1 = pd(b, q1, v1)
    rows = {}
    for i, u in enumerate((u0, u1)):
        for j, gains in enumerate((a, b)):
            pack = a.copy()
            pack[:, :, 3:5] = gains[:, :, 3:5]
            if i + j:
                pack[:, :, 0] = equivalent(q0, v0, pack[:, :, 3], pack[:, :, 4], u)
            discrepancy = abs(pd(pack, q0, v0) - u).max()
            tl.need(discrepancy < 1e-9, "wrong equivalence")
            rows[f"eq{i}{j}"] = (pack, discrepancy)
    for name, fields in [
        ("q", slice(0, 1)),
        ("gains", slice(3, 5)),
        ("legs", slice(0, 5)),
    ]:
        pack = a.copy()
        pack[:, :, fields] = b[:, :, fields]
        rows[name] = (pack, None)
    return rows


def swap(c, w, pack):
    times = c.d["board_ns"]
    u = c.sim["mit"].copy()
    u[c.off : c.off + tl.H, :12] = pack
    return ir.command(times, u, c.t, ir.N, w.delay, True)


def isolate(raw, c, nom):
    records = []
    for key, (pack, discrepancy) in packs(c, nom).items():
        w = ir.deepcopy(nom)
        seq = swap(c, w, pack)
        out, d, rows = ir.rollout(w, seq, 0.7)
        if key == "eq00":
            ir.match_base(c, out)
        diff, axes = ir.compare(raw, c, out)
        limits = w.joint_range
        beyond = ((pack[:, :, 0] < limits[:, 0]) | (pack[:, :, 0] > limits[:, 1])).sum()
        record = dict(
            event=c.tag,
            key=key,
            equality_error_Nm=discrepancy,
            out_of_range=beyond,
            worst_leg_rmse_rad=axes[:12].max(),
            **diff,
        )
        for name in ("rolling_z", "side_z", "angular_z"):
            record[name] = sum(q[name] for q in rows if q["wheel"] == "all")
        records.append(record)
    return records


def feedback(cases, mu, ratio):
    d = cases[0].d
    w = cd.physical(World(controller=Controller()), mu, ratio)
    w.reset(**real.observed_initial(d))
    base = cases[0].sim
    archive = []
    outcome = "complete"
    for i, target in enumerate(d["u"]):
        ori = yaw(w.data)
        vel = w.data.qvel[:6].copy()
        pos = w.data.qpos.copy()
        feedback = w.data.qvel[w.vi]
        sat = w.saturation.copy()
        try:
            u = w.step(target)
        except ValueError as exc:
            if str(exc) != "invalid mode or request" or w.down[2] <= -0.65:
                raise
            outcome = "attitude_reject"
            break
        archive.append((ori, vel, pos, feedback, u, w.saturation - sat))
    fields = "yaw vel pos dq mit clips".split()
    dump = {
        k: np.array(v) for k, v in zip(fields, zip(*archive, strict=True), strict=True)
    }
    if (mu, ratio) == (0.7, 100):
        for x, y in [("vel", "velocity"), ("dq", "dq"), ("mit", "mit")]:
            np.testing.assert_array_equal(dump[x], base[y])
        np.testing.assert_array_equal(dump["pos"][:, :7], base["base"])
        np.testing.assert_array_equal(dump["pos"][:, w.qi], base["q"])
        np.testing.assert_array_equal(dump["clips"].cumsum(axis=0), base["saturation"])
    delta = np.degrees(np.unwrap(dump["yaw"]) - dump["yaw"][0]) - (
        cases[0].y[: len(archive)] - cases[0].y[0]
    )
    rows = []
    dump.update(
        last_pose=w.data.qpos.copy(),
        last_vel=w.data.qvel.copy(),
        last_down=w.down.copy(),
        last_saturation=w.saturation.copy(),
    )
    complete = outcome == "complete"
    tl.need(complete == (len(delta) == len(d["u"])), "incorrect completion")
    for c in cases:
        i = c.off
        b = slice(i, i + tl.H)
        status = outcome if c.end > len(delta) else "complete"
        if status != "complete":
            tl.need(i >= len(delta), "check partially observed release")
            rows.append(
                dict(
                    event=c.tag,
                    mu=mu,
                    ratio=ratio,
                    err_600_deg=None,
                    clips_action=dump["clips"][c.on :].sum(),
                    wheel_limit_action=(abs(dump["mit"][c.on :, 12:, 1]) >= 15).sum(),
                    outcome=status,
                )
            )
            continue
        end = delta[c.end] if c.end < len(delta) else np.median(delta[-25:])
        metric = dict(
            event=c.tag,
            mu=mu,
            ratio=ratio,
            err_600_deg=delta[i + tl.H] - delta[i],
            err_at_zero_deg=delta[i + 18] - delta[i],
            err_legacy_end_deg=end - delta[i],
            prior_bias_deg=delta[i],
            at_off_rate=dump["vel"][i, 5],
            gyro_z=tl.rms(dump["vel"][b, 5] - d["imu"][b, 5]),
            wheel=tl.rms(dump["dq"][b, 12:] - d["state"][b, 12:, 1]),
            leg=tl.rms(dump["pos"][b][:, w.qi[:12]] - d["state"][b, :12, 0]),
            clips_600=dump["clips"][b].sum(),
            wheel_limit_600=(abs(dump["mit"][b, 12:, 1]) >= 15).sum(),
            clips_action=dump["clips"][c.on : c.end].sum(),
            wheel_limit_action=(abs(dump["mit"][c.on : c.end, 12:, 1]) >= 15).sum(),
        )
        metric.update(outcome=status)
        rows.append(metric)
    full = dict(
        start=cases[0].tag,
        mu=mu,
        ratio=ratio,
        total_clips=dump["clips"].sum(),
        total_wheel_limit=(abs(dump["mit"][:, 12:, 1]) >= 15).sum(),
        ticks=len(delta),
        outcome=outcome,
        gravity_z=w.down[2],
        at_end_tilt=np.degrees(np.arccos(np.clip(-w.down[2], -1, 1))),
        first_clip=(
            int(np.flatnonzero(dump["clips"].any(axis=1))[0])
            if dump["clips"].any()
            else None
        ),
        yaw_rmse_deg=tl.rms(delta) if complete else None,
        final_deg=np.median(delta[-25:]) if complete else None,
        end_speed=np.linalg.norm(w.data.qvel[:3]) if complete else None,
        end_rate=np.linalg.norm(w.data.qvel[3:6]) if complete else None,
    )
    return rows, full, dump


def run(out, workers):
    raw, cases = tl.load()
    snaps, _ = ir.nominal(cases)
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        legs = [pool.submit(isolate, raw, c, snaps[c.tag]) for c in cases]
        full = [
            pool.submit(feedback, group, mu, ratio)
            for group, (mu, ratio) in ir.product((cases[:1], cases[1:]), ir.SURFACES)
        ]
        legrows = [r for f in legs for r in f.result()]
        frecs = []
        runs = []
        for f in full:
            pieces, total, arrays = f.result()
            frecs.extend(pieces)
            runs.append(total)
            name = "{start}_{mu}_{ratio}.npz".format(**total)
            with (out / name).open("xb") as stream:
                np.savez_compressed(stream, **arrays)
    tl.table(out / "腿位增益.csv", legrows)
    tl.table(out / "全程闭环.csv", frecs)
    tl.table(out / "整段条件.csv", runs)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
