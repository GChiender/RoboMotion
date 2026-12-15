"""SR13. Numerical resolution of the four frozen SR12 P30W turns, offline only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'traction'))
import servo_grid as sg
from servo_grid import tc, dyn, s, MS, require, digest, summarize, trace_metrics, write, table

LEVELS = (500_000, 250_000, 125_000, 62_500)
DELAYS = dict(base=0, mid=4_500_000, lag=6_000_000, native=4_500_000)
ROOT = tc.SOURCE / '时步收敛与同指令复验'
OUT = ROOT / '策略闭环'


def mesh(t0, end, step, events):
    require(type(step) is int and step in LEVELS and end > t0 and events.ndim == 1
            and events.dtype == np.int64, 'invalid solver period or event clock')
    return np.union1d(np.arange(t0, end, step, dtype=np.int64),
                      np.r_[events[(events > t0) & (events < end)], np.int64(end)])


def schedule(c, tag, end):
    require(tag in DELAYS and c['t0'] < end <= c['end'], 'unknown arm or interval')
    ticks = c['ticks'][c['warm']:c['ticks'].searchsorted(end, 'right')]
    require(len(ticks) > 0 and ticks[0] > c['t0'], 'no decision')
    motion = ticks[(ticks >= c['switch']) & (ticks <= c['stand'])]
    extra = motion + DELAYS['mid']
    if tag != 'native':
        extra = np.r_[extra, motion + DELAYS['lag']]
    return ticks, extra


def clock(c, tag, h, end):
    ticks, extra = schedule(c, tag, end)
    pre, cmd = s.history(c, DELAYS[tag] / MS)
    changed = np.any(np.diff(cmd[:, ::4, :], axis=0) != 0, axis=(1, 2))
    events = np.r_[ticks, ticks + 4 * MS, pre[1:][changed] + 4 * MS, extra]
    return mesh(c['t0'], end, h, events)


def integrate(c, tag, h, end):
    """Keep every original boundary. Add integration nodes without publishing extra MIT."""
    expected = clock(c, tag, h, end)
    t0, anchor = c['t0'], c['anchor']
    ticks, extra = schedule(c, tag, end)
    # Both engines still construct their own MIT updates and the original regular grid.
    # Only add the requested subdivisions and common-grid comparison nodes.
    finer = np.arange(t0, end, h, dtype=np.int64)
    if tag != 'native':
        finer = np.r_[finer, extra]
    left, right = (sg.Grid(t0, end, dyn.STEP_NS, finer) for _ in range(2))
    card, bot = tc.plant()
    mode = 'mid' if tag == 'native' else tag
    with patch.object(s, 'np', left), patch.object(dyn, 'np', right):
        raw, applied, sim, loads = s.roll(c, card, bot, mode, end)
    require(left.called == right.called == 1, 'missing solver clock')
    np.testing.assert_array_equal(expected, sim['t_ns'])
    np.testing.assert_array_equal(raw, applied)
    before, prefix = s.history(c, DELAYS[tag] / MS)
    stamps = np.r_[before, ticks] - anchor
    delay = np.tile([4 * MS, 0, 0, DELAYS[tag]], 4)
    mit = np.concatenate((prefix, applied[:, np.argsort(c['order'])]))
    on = stamps[:, None] + delay
    grid = expected - anchor
    active = sim['effective_command_index']
    require(active.min() >= 0 and active.max() < len(stamps), 'queue out of range')
    # Independently recover queue indices, and check torque against the solver in blocks.
    for j in range(16):
        np.testing.assert_array_equal(on[:, j].searchsorted(grid, 'right') - 1, active[:, j])
    for i in range(0, len(grid), 8192):
        ix = slice(i, i+8192)
        ctrl = mit[active[ix], np.arange(16)]
        q, dq, ff, kp, kd, cap = ctrl.transpose(2, 0, 1)
        limit = np.minimum(cap, bot.limits)
        expected_tau = ff + kp * (q - sim['q'][ix]) + kd * (dq - sim['dq'][ix])
        np.testing.assert_allclose(sim['tau'][ix], np.clip(expected_tau, -limit, limit),
                                   atol=1e-10, rtol=0)
    data = dict(mit=raw, tick_ns=ticks-anchor, names=np.asarray(dyn.JOINTS),
                order=c['order'], model_mit=mit, stamps=stamps, on=on,
                contact_ns=np.array([x[0] for x in loads], dtype=np.int64)-anchor,
                forces=np.array([x[1:] for x in loads]), zero=c['bounds'][3]-anchor)
    return data, sim


def frozen():
    require(dyn.STEP_NS == 500_000 and sg.manifest() == tc.read(sg.UNIFIED / 'contract.json'),
            'SR12 source mismatch')
    for root in (sg.NATIVE, sg.UNIFIED):
        index = tc.read(root / 'index.json')
        require(not index['physical_transfer'] and not index['independent'], 'wrong data scope')
        for name, sha in index['files'].items():
            require(tc.sha(root / name) == sha, 'SR12 drift: '+name)
    return dict(cases=tc.CASES, steps=list(LEVELS), delays=DELAYS,
                source={p.name:tc.sha(p) for p in (Path(__file__), HERE / 'closed_plan.md')},
                prior={p.name:tc.sha(p/'index.json') for p in (sg.NATIVE, sg.UNIFIED)},
                numpy=np.__version__, mujoco=dyn.mj.__version__, independent=False,
                physical_transfer=False, base_model=tc.plant()[0]['profiles']['ref_j']['fingerprint'])


def label(name, tag, step):
    return f'{name}-{tag}-{step}'


def anchor_check(c, tag, data, v, grid):
    root = sg.NATIVE if tag == 'native' else sg.UNIFIED
    arm = 'mid' if tag == 'native' else tag
    with np.load(root/(c['name']+'-'+arm+'.npz'),allow_pickle=False) as ref:
        for key, val in v.items():
            np.testing.assert_array_equal(val, ref[key])
        if tag == 'native':
            for k, j in [('mit','raw'), ('contact_ns','contact_ns'), ('forces','forces')]:
                np.testing.assert_array_equal(data[k], ref[j])
        else:
            np.testing.assert_array_equal(grid, ref['t'])
            for k,j in [('mit','cmd'), ('model_mit','model_mit'), ('stamps','stamps'), ('on','on')]:
                np.testing.assert_array_equal(data[k], ref[j])


def evaluate(args):
    name, tag, h, folder = args
    c = tc.load_case(name)
    data, sim = integrate(c, tag, h, c['end'])
    metrics, v = tc.compare(c['meta'], c['anchor'], c['real'], sim)
    grid = sim['t_ns']-c['anchor']
    if h == LEVELS[0]:
        anchor_check(c, tag, data, v, grid)
    b = trace_metrics(c, v)
    summary = summarize(name, tag, metrics['summary'], b)
    summary.update(step_ns=h, grid_sha256=digest([grid]), solver_steps=len(grid)-1,
                   min_ns=int(np.diff(grid).min()), max_ns=int(np.diff(grid).max()))
    file = folder / (label(name, tag, h)+'.npz')
    # Native clocks of both simulated and real samples are retained, with no fitted shift.
    np.savez(file, **v, **data, grid=grid)
    meta = dict(metrics=metrics, braking=b, summary=summary, sha256=tc.sha(file),
                anchor_ns=int(c['anchor']), source_sha256=c['meta']['native_sha256'],
                start=int(c['bounds'][0]-c['anchor']), switch=int(c['switch']-c['anchor']),
                stand=int(c['stand']-c['anchor']), replayed=True, physical_transfer=False,
                independent=False, base_reproduced=(h==LEVELS[0]))
    write(file.with_suffix('.json'), meta)
    print(name,tag,h,summary['solver_steps'],round(summary['end_error'],4),
          round(summary['yaw_rmse'],4),round(summary['extra_return'],4),flush=True)
    return summary


def main(folder):
    initial = frozen()
    folder.mkdir(exist_ok=False)
    write(folder/'contract.json',initial)
    tasks = [(n,k,h,folder) for h in LEVELS for n in tc.CASES for k in DELAYS]
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(evaluate,tasks))
    require(initial == frozen(),'source changed')
    for n in tc.CASES:
        for h in LEVELS:
            shared = [r['grid_sha256'] for r in results if r['case']==n and
                      r['step_ns']==h and r['arm']!='native']
            require(len(shared)==3 and len(set(shared))==1,'common clocks differ')
    table(folder/'逐次误差.csv', results)
    write(folder/'index.json',dict(files={p.name:tc.sha(p) for p in sorted(folder.iterdir())},
                                   physical_transfer=False, independent=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',nargs='?',type=Path,default=OUT)
    main(parser.parse_args().folder)
