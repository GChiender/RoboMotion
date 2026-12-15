"""Fixed historical P30W series. Replay the original actor after each causal cutoff."""
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s2r_precision import attitude_run as ar
from . import drive

c = ar.c
WORK = c.ROOT / 'unit_tests/task_p30w_s2r_provenance/drive'
NAMES = ['fit1', 'full', 'mean', 'gap', 'robust', 'shrink', 'reverse']
BASE = c.base.initialize


def save_speed(path, values):
    """Write the numeric tensor as NumPy archive with a deterministic member header."""
    if values.dtype != np.float64 or values.ndim != 3 or values.shape[1:] != (5,12):
        raise ValueError('expected speed matrix')
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as archive:
        with archive.open('speed.npy', 'w', force_zip64=True) as stream:
            np.lib.format.write_array(stream, values, allow_pickle=False)


def load_speed(path):
    with np.load(path, allow_pickle=False) as z:
        if z.files != ['speed']:
            raise ValueError('speed archive contents')
        return z['speed']


def predictor(par, group, record):
    def predict(*args):
        name = args[-2]
        if name in NAMES[:2]:
            return ar.projected(*args, par, group)
        sample = []

        def initialize(*rest):
            state = BASE(*rest)
            robot = state[0]
            d = robot.data
            if d.qvel[:2].any():
                raise ValueError("horizontal initial speed must be zero")
            direction, vel, gap = drive.constraints(robot.world.model, d, robot.wheel_ids)
            speed = drive.estimate(vel, gap, name)
            d.qvel[:2] = direction*speed
            sample.append(np.r_[speed, direction, vel, gap, d.qvel[2]])
            return state

        with patch.object(c.base, 'initialize', initialize):
            result = ar.projected(*args[:-2], 'full', args[-1], par, group)
        record.append(sample[-1])
        return result
    return predict


def trial(job):
    tasks, par = job
    samples = []
    pred = predictor(par, tasks[3][0], samples)
    with patch.object(c, 'predict', pred), patch.object(c, 'NAMES', NAMES):
        row = c.trial(tasks)
    old, dest = tasks[1:3]
    with np.load(old / row['file']) as prior, np.load(dest / row['file']) as result:
        for key in ('start', 'cutoff', 'truth', 'gyro', 'axes'):
            np.testing.assert_array_equal(result[key], prior[key])
        for i, name in enumerate(NAMES[:2]):
            j = list(prior['models']).index(name)
            for key in ('sim', 'mit', 'normal'):
                np.testing.assert_array_equal(result[key][:, i], prior[key][:, j])
    obs = np.array(samples).reshape(row['n'], len(NAMES)-2, 12)
    for i in range(1, obs.shape[1]):
        np.testing.assert_array_equal(obs[:, i, 1:], obs[:, 0, 1:])
    file = dest / (row['segment'] + '_speed.npz')
    save_speed(file, obs)
    return dict(row, estimates=c.sha(file))


def settings(inputs, old):
    files = [Path(__file__), Path(drive.__file__), Path(ar.__file__), Path(c.__file__),
             Path(c.s.state.__file__), Path(c.base.__file__), WORK/'plan.md']
    return dict(code={str(p.relative_to(c.ROOT)): c.sha(p) for p in files},
                reference=c.sha(old/'冻结.json'), derived=c.sha(inputs[0]/'inputs.json'),
                numpy=np.__version__, mujoco=c.mj.__version__, python=sys.version,
                inputs=list(map(str, inputs)), source=str(old), models=NAMES,
                train=list(c.TRAIN), review=list(c.TEST))


def selection(data, stage, frozen=None):
    # Columns from contact_run.select excluding post-cut proximity proxy.
    metrics = np.stack(list(data.values()))[:, :, 1:]
    ratio = metrics / metrics[:, 1:2, :]
    score = ratio[:, :, 0].mean(axis=0)
    idx = int(score[2:-1].argmin()) + 2 if stage == 'train' else NAMES.index(frozen)
    worst = ratio[:, idx].max()
    return dict(selected=NAMES[idx], relative20=dict(zip(NAMES, score.tolist())),
                worst=float(worst), passes=bool(worst <= 1.05 and score[idx] < 1.))


def validate(inputs, old, out):
    lock = c.load(out/'冻结.json')
    c.require(lock['config'] == settings(inputs, old), "model lock")
    for key, val in lock['dev'].items():
        c.require(c.sha(out/'开发'/key) == val, "development changed")
    return lock


def run(inputs, old, out, stage):
    train = stage == 'train'
    dest = out / {'train': '开发', 'review': '复验'}[stage]
    if train:
        out.mkdir()
        config = settings(inputs, old)
    else:
        lock = validate(inputs, old, out)
    dest.mkdir()
    par = c.load(old/'冻结.json')['estimate']
    R = c.body.load(inputs[0], 'D1L')['R']
    jobs = [((inputs, old/dest.name, dest, name, j, R), par)
            for name in (c.TRAIN if train else c.TEST)
            for j in range(1+int(name.startswith('D')))]
    with c.ProcessPoolExecutor(max_workers=4, initializer=configure) as pool:
        rows = list(pool.map(trial, jobs))
    c.require(sum(r['n'] for r in rows) == (169 if train else 161), "coverage")
    c.csv_out(dest/'轨迹.csv', rows)
    with patch.object(c, 'NAMES', NAMES):
        data = c.select(dest)
    scores = selection(data, stage, None if train else lock['scores']['selected'])
    print(scores)
    if train:
        c.require(settings(inputs, old) == config, "inputs changed")
        c.write(out/'冻结.json', dict(config=config, scores=scores,
                dev={p.name:c.sha(p) for p in sorted(dest.iterdir())}))
    else:
        c.write(out/'复验.json', dict(lock=c.sha(out/'冻结.json'), scores=scores))


def configure():
    c.s.au.WORK = c.s.e.SCRATCH = c.s.policy_clock.WORK = WORK


if __name__ == '__main__':
    *files, old, out, stage = sys.argv[1:]
    run(tuple(map(Path, files)), Path(old), Path(out), stage)
