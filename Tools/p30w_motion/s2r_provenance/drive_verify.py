"""Recompute every variant and initial estimate with strict input prefixes."""
import sys
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
from . import drive_gate, drive_run as d
from .drive_run import c, load_speed


def task(job):
    inputs, folder, tag, par, gated = job
    with (drive_gate.experiment() if gated else nullcontext()):
        with np.load(folder/(tag+'.npz')) as f:
            z = dict(f)
        speed = load_speed(folder/(tag+'_speed.npz'))
        raw, b = c.s.state.source(inputs, tag[:2] if tag.startswith('D') else tag)
        order = [list(raw['joint_names']).index(k) for k in z['axes']]
        np.testing.assert_array_equal(z['models'], d.NAMES)
        resets = [c.s.Reset() for _ in d.NAMES]
        estimates = []
        predict = d.predictor(par, tag[0], estimates)
        with patch.object(c, 'predict', predict), patch.object(c, 'NAMES', d.NAMES):
            for i in reversed(range(len(z['start']))):
                at = int(z['start'][i])
                prefix = {}
                for k in ['state', 'imu', 'target', 'cmd']:
                    t = k+'_board_ns'
                    use = raw[t] < at
                    prefix[t] = raw[t][use].copy()
                    prefix[k] = raw[k][use].copy()
                estimates.clear()
                out = c.closed(prefix, at, int(b['edges'][0,0]), order,
                               int(b['board'].searchsorted(at)), resets, z['R'])
                np.testing.assert_array_equal(estimates, speed[i])
                for key in ('aux', 'frame'):
                    y = out.pop(key)
                    if key == 'aux':
                        np.testing.assert_array_equal(y[:,:40,:,0].mean(1), z['normal'][i])
                    if z['step'][i] >= 0:
                        np.testing.assert_array_equal(y[:,z['step'][i]], z[key][i])
                for k,x in out.items():
                    np.testing.assert_array_equal(x, z[k][i])
        return (folder.parent.name, folder.name, tag, len(z['start'])*len(resets))


def check(inputs, old, out):
    par = c.load(old/'冻结.json')['estimate']
    jobs = []
    for dest, gated in [(out, False), (out/'一致性', True)]:
        with (drive_gate.experiment() if gated else nullcontext()):
            lock = d.validate(inputs, old, dest)
            review = c.load(dest/'复验.json')
            c.require(review['lock'] == c.sha(dest/'冻结.json'), 'review lock')
            c.require(lock['scores']['selected'] == review['scores']['selected'], 'selection')
            for stage in ('开发', '复验'):
                for row in c.read(dest/stage/'轨迹.csv'):
                    tag = row['segment']
                    c.require(c.sha(dest/stage/row['file']) == row['sha256'], 'file')
                    c.require(c.sha(dest/stage/(tag+'_speed.npz')) == row['estimates'], 'speed')
                    jobs.append((inputs, dest/stage, tag, par, gated))
    with c.ProcessPoolExecutor(max_workers=7, initializer=d.configure) as pool:
        results = list(pool.map(task, jobs))
    for row in results:
        print(*row)
    total = sum(r[-1] for r in results)
    c.require(total == 2*7*330, 'coverage')
    print(total, 'identical')


if __name__ == '__main__':
    *files, old, out = map(Path, sys.argv[1:])
    check(tuple(files), old, out)
