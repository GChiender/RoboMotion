"""Offline scoring of an accepted P30W stand, hold, sit and release group."""
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONTACT = ROOT / 'contact'
sys.path.insert(0, str(CONTACT))
from geometry import PREV, build, bundle, dyn, read, sha, write, windows_checked
from fit import history, require_damping
from experiment import (MS, NS, audit, boundaries, check_heart, check_imu, compare,
                        edge_results, enrich, phase_metrics)


def _load(source):
    robot, spec, cfg, _, params, _ = bundle(source)
    main = source / '支撑与响应复验'
    extra = main / '补充'
    for path, script in [(main, 'replay_support.py'), (extra, 'supplement.py')]:
        index = read(path / 'index.json')
        if (sha(path / 'fixed.json') != index['fixed_sha256']
                or sha(CONTACT / script) != index['code_sha256']):
            raise ValueError('SR9 archive changed')
    fixed = read(extra / 'fixed.json')
    if (fixed['main_hash'] != sha(main / 'index.json')
            or fixed['previous_index_sha256'] != sha(source / PREV / 'index.json')
            or any(sha(CONTACT / k) != v for k, v in fixed['code'].items())):
        raise ValueError('SR9 source changed')
    profiles = {name: fixed['profiles'][name] for name in ('sr8', 'ref_j')}
    models = {}
    for name, profile in profiles.items():
        bot = build(robot, spec, params, profile)
        if (profile['kind'] != name or profile['step_ns'] != dyn.STEP_NS
                or profile['fingerprint'] != dyn.model_fingerprint(bot)):
            raise ValueError(f'{name} model drift')
        models[name] = bot
    card = dict(profiles=profiles, mujoco=cfg['mujoco'], urdf_sha256=cfg['urdf_sha256'],
                step_ns=dyn.STEP_NS, added_j=params['inertia']['added_j'],
                effective_parameters=cfg['effective_parameters'], joints=list(dyn.JOINTS),
                sr9_fixed_sha256=sha(extra / 'fixed.json'),
                sr8_frozen_sha256=sha(source / PREV / 'frozen.json'))
    return card, models


def model_card(source: Path) -> dict:
    """Load the archived parameter chain without opening any recordings."""
    return _load(source)[0]


def _digest(inputs):
    # SR8 and SR9 hash the exact int64 board timestamps and 16 x 6 active fields.
    return hashlib.sha256(inputs[3].tobytes() + inputs[4].tobytes()).hexdigest()


def _simulate(bot, hist, card):
    parameters = card['effective_parameters']
    sim = dyn.simulate(bot, *hist[:5], parameters=parameters)
    grid = sim['t_ns']
    if (grid[0] != hist[0] or grid[-1] != hist[1] or np.any(np.diff(grid) <= 0)
            or np.diff(grid).max() > card['step_ns']):
        raise ValueError('unexpected integration grid')
    for j, name in enumerate(card['joints']):
        t = grid - parameters[name]['delay_ms'] * MS
        expected = hist[3].searchsorted(t, 'right') - 1
        if expected[0] < 0 or not np.array_equal(sim['effective_command_index'][:, j], expected):
            raise ValueError(f'{name} changed MIT timeline')
    return sim


def _checked_marks(w, marks):
    if len(marks) != 4 or any(type(t) is not int and not isinstance(t, np.integer) for t in marks):
        raise ValueError('expected four integer board timestamps')
    marks = list(map(int, marks))
    a, hold, sit, release = marks
    start, stop = a - 2*NS, release + 2*NS
    if (not 0 < start < a < hold < sit < release < stop <= np.iinfo(np.int64).max
            or sit - hold < 5*NS):
        raise ValueError('expected rise, >=5 s hold, sit and release')
    t, cmd = w['raw_target_send_ns'], w['raw_target']
    if marks != boundaries(t, cmd, a):
        raise ValueError('phase marks disagree with MIT')
    # Check the requested margins, even before the causal simulation start.
    for name, stamps in [('imu', w['raw_imu_send_ns']), ('target', t), ('state', w['send_ns'])]:
        mask = (stamps >= start) & (stamps < stop)
        selected = stamps[mask]
        gap = dyn.MAX_GAP_NS[name]
        if not len(selected) or selected[0] - start > gap or stop - selected[-1] > gap:
            raise ValueError(f'incomplete {name} margin')
        if name == 'imu':
            check_imu(selected, w['raw_imu'][mask])
        elif name == 'target':
            check_heart(cmd[mask, :, 6])
    if audit(w, start, stop-1)['issues']:
        raise ValueError('gap or non-nominal joint feedback')
    require_damping(t, cmd, release, stop-1)
    return marks


def score_group(source: Path, w: dict, marks: list[int], out: Path) -> dict:
    """Simulate from a single causal state per model. All phase intervals are half-open."""
    if out.exists():
        raise FileExistsError(out)
    # decode() returns lists for schema labels; archived NPZ windows use arrays.
    w = dict(w)
    for key, expected in [('joint_names', dyn.JOINTS), ('target_fields', dyn.TARGET_FIELDS),
                          ('imu_fields', dyn.IMU_FIELDS)]:
        if not np.array_equal(w[key], expected):
            raise ValueError(f'unexpected {key}')
        w[key] = np.asarray(w[key])
    marks = _checked_marks(w, marks)
    a, hold, sit, release = marks
    end = release + 2*NS
    bounds = [a, hold, sit, release, release + 300*MS, release + 1200*MS, end]
    spans = list(zip(('rise', 'hold', 'sit', 'release', 'late', 'remaining'), bounds, bounds[1:]))
    meta = dict(kind='stand')
    # inputs() and the simulator both use an inclusive right endpoint.
    inputs, proof = windows_checked(meta, w, dict(anchor=a, stop=end-1))
    hist = history(w, inputs)
    for key, initial in inputs[2].items():
        np.testing.assert_array_equal(initial, hist[2][key])
    card, models = _load(source)
    result = dict(scope='single_group_comparison', independent_validation=False,
                  marks=marks, window=proof, prehistory_start_ns=int(hist[3][0]),
                  history_sha256=_digest(hist), model_card=card, models={})
    real = inputs[5]
    curves = {}
    for name, bot in models.items():
        sim = _simulate(bot, hist, card)
        metrics, v = compare(meta, a, real, sim)
        enrich(v, a, real, sim)
        phases = {k: phase_metrics(v, left-a, right-a) for k, left, right in spans}
        edges = {k: edge_results(w, inputs, sim, left, right)
                 for k, left, right in spans if k in ('rise', 'sit', 'release')}
        curves[name] = {k: x for k, x in v.items() if '_geometry_' not in k}
        result['models'][name] = dict(fingerprint=card['profiles'][name]['fingerprint'],
                                      phases=phases, edges=edges, metrics=metrics)
    out.mkdir(parents=True, exist_ok=False)
    for name, data in curves.items():
        path = out / f'{name}.npz'
        np.savez_compressed(path, **data)
        result['models'][name].update(curves=path.name, curves_sha256=sha(path))
    write(out / 'result.json', result)
    return result
