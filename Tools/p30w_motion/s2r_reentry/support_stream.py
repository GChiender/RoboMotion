"""Reconstruct dense SR9 references. Real telemetry is used only in the paired scorer."""
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s2r_clearview import load_stream as source
from s2r_clearview.load_math import align, shares
from s2r_pivot import free, grip_math, grip_stream
from s2r_response.drive_read import segment

HERE = Path(__file__).resolve().parents[3] / 'unit_tests/task_p30w_s2r_reentry/support'
OLD = source.HERE / '正式/comparison.csv'
HASH = '203b5bea9705a63b12bb2c4eb40b6147002318dacb95b36e100485acc6dc64eb'
MS = free.MS
PAD = source.PAD
require = free.require


def diag(a):
    p = shares(a)
    return p[:, 0] + p[:, 3]


def confirm(event):
    """Raw zero-shift estimates must reproduce the sealed 700 ms study."""
    require(free.sha(OLD) == HASH, 'load reference changed')
    with OLD.open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['event'] == event['event']]
    require(len(rows) == 4, 'coverage')
    for r in rows:
        j = (event['t'] >= int(r['start_ms'])) & (event['t'] < int(r['stop_ms']))
        real = event['real'][j]
        sim = event['sim'][j]
        require(int(r['n']) == j.sum(), 'prior support')
        values = dict(diag_real=real[:, 0].mean(), diag_sim=sim[:, 0].mean(),
                      diag_contact=sim[:, 1].mean(), gyro_z=real[:, 5].mean(),
                      sim_gyro_z=sim[:, 5].mean(),
                      diag_rmse=np.mean((real[:, 0]-sim[:, 0])**2)**.5,
                      gyro_z_rmse=np.mean((real[:, 5]-sim[:, 5])**2)**.5)
        for k, v in values.items():
            np.testing.assert_allclose(float(r[k]), v, atol=5.1e-9, rtol=0.)


def capture(source_key):
    group = free.DEV if source_key in free.DEV else free.CHECK
    key, raw, args, events = next(x for x in free.source(group) if x[0] == source_key)
    stream = segment(key, raw, args)
    job = free.inputs(key, raw, args, events, 'full')
    _, _, _, blocks, _ = job
    # Extension points tell the existing observer where to save additional dense
    # samples. Only the original MIT transitions in events are scored as stops.
    for name, at in events.items():
        for d in (-3, -2, -1, 1):
            blocks[f'{name}@{d}'] = (at + d * 706 * MS, None, None)
    order = [list(raw['joint_names']).index(n) for n in args['names']]
    require(args['names'] == [leg+'_'+a+'_joint' for a in ('hip','thigh','calf','foot')
                              for leg in grip_stream.LEGS], 'axis order')
    positions = {}
    for name, at in sorted(events.items(), key=lambda x: x[1]):
        a, b = stream['t'].searchsorted([at - 2350*MS, at + 920*MS])
        require(PAD < a < b < len(stream['t'])-PAD, 'insufficient history')
        positions[name] = np.arange(a-PAD, b+PAD)
    times = stream['t'][np.concatenate(list(positions.values()))]
    clock = args['t']
    grid = align(times, clock[0], len(clock)*40)
    with patch.object(source, 'HERE', HERE):
        w, (state, act, force) = source.capture(job, set(grid))
    ids = grip_stream.verify_model(w.model, args['names'])
    reference = free.original(key, 'full')
    targets = reference['mit'][:, 12:, 4]
    require(np.all(targets == targets[:, :1]), 'sim wheel switch')
    switches = reference['tick'][np.flatnonzero(np.diff(targets[:, 0]) == 2) + 1]
    np.testing.assert_array_equal(switches, reference['switch'])
    require(len(switches) == len(positions), 'stop count')
    result, cursor = [], 0
    for (name, idx), simulated_at in zip(positions.items(), switches):
        at = events[name]
        block = slice(cursor, cursor+len(idx))
        cursor += len(idx)
        t = stream['t'][idx]
        ts = clock[0] + grid[block] * free.STEP
        gyro, quat = grip_math.imugrid(t, raw['raw_imu_send_ns'], raw['raw_imu'])
        q, v, effort, pd = (stream[x][idx][:, order] for x in ('q','v','e','p'))
        s = state[block]
        real = source.estimate(w, ids, t, quat[:, [3,0,1,2]], q, gyro, v, effort, pd)
        sim = source.estimate(w, ids, ts, s[:, 3:7], s[:, 10:26], s[:, 7:10],
                              s[:, 26:42], act[block])
        keep = slice(PAD, -PAD)
        obs = np.column_stack((diag(real['static']), diag(real['mit']), diag(real['angular']),
                               gyro[keep], q[keep,:12], v[keep,12:], effort[keep,:12]))
        pred = np.column_stack((diag(sim['static']), diag(force[block][keep]), diag(sim['angular']),
                                s[keep,7:10], s[keep,10:22], s[keep,38:42], act[block][keep,:12]))
        require(np.isfinite(obs).all() and np.isfinite(pred).all() and obs.shape == pred.shape,
                'invalid telemetry')
        event = dict(event=name, at=int(at), sim_at=int(simulated_at), real=obs, sim=pred,
                     t=(t[keep]-at)/MS, sim_t=(ts[keep]-at)/MS,
                     sha=stream['summary']['source_sha'])
        confirm(event)
        result.append(event)
    return result
