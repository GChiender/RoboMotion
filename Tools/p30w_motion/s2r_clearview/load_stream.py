"""Pair observed board times with pre-step positions and synchronized MuJoCo forces."""
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from s2r_coast import load_contact as geom
from s2r_pivot import free, grip_math, grip_stream
from s2r_response import drive_read
from .load_math import acceleration, align, vertical

HERE = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_s2r_clearview/load'
MS = 1000000
PAD = 5


def capture(job, index):
    """Keep the archived rollout unchanged. Euler forces refer to the pre-step state."""
    step = mj.mj_step
    original = free.phase.independent
    rows, setup = [], []
    n = 0

    def init(*args):
        r = original(*args)
        w = r.world
        ids = grip_stream.verify_model(w.model, job[1]['names'])
        if (w.model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
                or not np.isclose(w.model.opt.timestep, .0005)):
            raise ValueError('clock or integrator')
        setup.append((w, dict(zip(ids, range(4)))))
        return r

    def tap(m, d):
        nonlocal n
        if not setup:
            return step(m, d)
        if n in index:
            (w, lookup), = setup
            state = free.row(w, d)
            step(m, d)
            rows.append((state, d.qfrc_actuator[w.vi].copy(), geom.normals(m, d, lookup)))
        else:
            step(m, d)
        n += 1

    with patch.object(free, 'HERE', HERE), patch.object(free.phase, 'independent', init), \
            patch.object(mj, 'mj_step', tap):
        w, ref, _, ranges = free.parent(*job)
    # Separate the actor's initialization calls from the archived clock, then
    # validate each dense sample against the inner replay on its own timestamp.
    if n != len(ref['t']) * 40:
        raise ValueError('unexpected timebase')
    grid = ref['t'][0] + np.array(sorted(index)) * free.STEP
    checked = 0
    for _, _, times, x in ranges:
        selected = np.flatnonzero((grid >= times[0]) & (grid <= times[-1]))
        i = times.searchsorted(grid[selected])
        np.testing.assert_array_equal(times[i], grid[selected])
        np.testing.assert_array_equal(x[i], [rows[j][0] for j in selected])
        checked += len(selected)
    if checked < len(rows) - 2 * PAD * len(ranges):
        raise ValueError('short alignment')
    if len(rows) != len(index):
        raise ValueError('insufficient sampling')
    return w, tuple(map(np.array, zip(*rows)))


def estimate(w, ids, t, quat, q, omega, v, effort, pd=None):
    """Approximate missing translation acceleration with zero, compare inertial terms."""
    m = w.model
    d = mj.MjData(m)
    d.qpos[:3] = [0., 0., .56]
    vel = np.zeros((len(t), m.nv))
    vel[:, 3:6] = omega
    vel[:, w.vi] = v
    acc = acceleration(t, vel)
    inertia = np.zeros(m.nv)
    legs = w.vi[:12]
    cols = legs.reshape(3, 4).T
    result = {'static': [], 'angular': [], 'edge': []}
    if pd is not None:
        result['mit'] = []
    for i, a in enumerate(acc, PAD):
        d.qpos[3:7] = quat[i]
        d.qpos[w.qi] = q[i]
        d.qvel[:] = vel[i]
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_mulM(m, d, inertia, a)
        mid, edge = geom.points(m, d, ids)
        jac = geom.jac(m, d, ids, mid)
        jt = np.stack([j[:, c].T for j, c in zip(jac, cols)])
        bias = (d.qfrc_bias - d.qfrc_passive)[legs]
        rhs = bias - effort[i, :12]
        result['static'].append(vertical(jt, rhs))
        result['angular'].append(vertical(jt, rhs + inertia[legs]))
        edge_jac = geom.jac(m, d, ids, edge)
        edge_jt = np.stack([j[:, c].T for j, c in zip(edge_jac, cols)])
        result['edge'].append(vertical(edge_jt, rhs))
        if pd is not None:
            result['mit'].append(vertical(jt, bias - pd[i, :12]))
    return {name: np.array(values) for name, values in result.items()}


def series():
    for group in (free.DEV, free.CHECK):
        for key, raw, args, events in free.source(group):
            stream = drive_read.segment(key, raw, args)
            job = free.inputs(key, raw, args, events, 'full')
            order = [list(raw['joint_names']).index(n) for n in args['names']]
            for j, leg in enumerate(grip_stream.LEGS):
                expected = [leg + '_' + name + '_joint' for name in ('hip','thigh','calf','foot')]
                if args['names'][j::4] != expected:
                    raise ValueError('unexpected joint order')
            slices = {}
            t = stream['t']
            for name, at in sorted(events.items(), key=lambda item: item[1]):
                a, b = t.searchsorted([at - 300 * MS, at + 400 * MS])
                if not PAD < a < b < len(t) - PAD:
                    raise ValueError('missing padding')
                slices[name] = np.arange(a - PAD, b + PAD)
            times = t[np.concatenate(list(slices.values()))]
            clock = args['t']
            grid = align(times, clock[0], len(clock) * 40)
            w, (state, act, force) = capture(job, set(grid))
            ids = grip_stream.verify_model(w.model, args['names'])
            start = 0
            for name, idx in slices.items():
                block = slice(start, start + len(idx))
                start += len(idx)
                ts = t[idx]
                sim_t = clock[0] + grid[block] * free.STEP
                gyro, quat = grip_math.imugrid(ts, raw['raw_imu_send_ns'], raw['raw_imu'])
                q, v, e, pd = (stream[field][idx][:, order] for field in ('q','v','e','p'))
                s = state[block]
                real = estimate(w, ids, ts, quat[:, [3,0,1,2]], q, gyro, v, e, pd)
                sim = estimate(w, ids, sim_t, s[:, 3:7], s[:, 10:26], s[:, 7:10],
                               s[:, 26:42], act[block])
                keep = slice(PAD, -PAD)
                loads = {'contact': force[block][keep], **{'real_' + k: a for k,a in real.items()},
                         **{'sim_' + k: a for k,a in sim.items()}}
                feedback = np.stack([e, pd, act[block], v, s[:, 26:42]], axis=-1)[keep]
                yield dict(name=name, at=events[name], t=ts[keep], sim_t=sim_t[keep],
                           rate=gyro[keep, 2], sim_rate=s[keep, 9], loads=loads, axes=args['names'],
                           feedback=feedback, source=stream['summary']['source_sha'])
