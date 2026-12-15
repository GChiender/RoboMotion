"""Paired block sensitivity and per-wheel/leg/body diagnostics, post hoc only."""
from pathlib import Path
import sys

import numpy as np
from .drive_run import c, load_speed


def sensitivity(e, seed):
    """Paired delta RMSE in one continuous direction, resampling one-second blocks."""
    n = len(e)
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, (2000, (n+4)//5))
    idx = (start[..., None]+np.arange(5)).reshape(2000, -1)[:,:n] % n
    mse = (e*e).mean(-1)
    rms = np.sqrt(mse.mean(0))
    samples = np.sqrt(mse[idx].mean(axis=1))
    lo, hi = np.quantile(samples[:,1]-samples[:,0], [.025, .975])
    return dict(full=rms[0], estimate=rms[1], delta=rms[1]-rms[0], block_low=lo, block_high=hi)


def diagnose(folder, info, chosen, rows, seed):
    axes, paired, windows = rows
    tag = info['segment']
    with np.load(folder/info['file']) as f:
        z = dict(f)
    model = list(z['models']).index(chosen)
    pick = [1, model]
    obs = load_speed(folder/(tag+'_speed.npz'))[:,model-2]
    speed = obs[:,0]
    spread = obs[:,3:7].std(axis=1)
    gap = np.ptp(obs[:,7:11], axis=1)
    prefix = dict(model=chosen, stage=folder.name, source=info['source'], segment=tag)
    v, q, g = c.base.errors(z, 'sim')
    for j in range(len(z['start'])):
        report = dict(prefix, cutoff_ns=z['start'][j], vx_mps=speed[j], vz_mps=obs[j,-1],
                      dispersion_mps=spread[j], rim_height_range_mm=gap[j]*1000)
        for k, name in enumerate(z['axes'][12:]):
            report[name[:2]+'_vx_mps'] = obs[j,3+k]
            report[name[:2]+'_h_mm'] = 1000*obs[j,7+k]
        for h in (0, 4, 9):
            report['delta_mse_wheel_'+str(20*(h+1))] = np.diff((v[j,pick,h]**2).mean(axis=1))[0]
        windows.append(report)
    for k in [0,4,9]:
        common = dict(prefix, horizon_ms=(k+1)*20, n=len(obs))
        for values, labels, field in [(v,z['axes'][12:],'wheel_rad_s'), (q,z['axes'][:12],'leg_rad'),
                                      (g,['gx','gy','gz'],'gyro_rad_s')]:
            metric = dict(common, signal=field)
            result = sensitivity(values[:,pick,k], seed)
            paired.append(dict(metric, updates=np.count_nonzero(speed),
                               dispersion_median_mps=np.median(spread), **result))
            for axis,name in enumerate(labels):
                rms = np.sqrt(np.mean(values[:,:,k,axis]**2, axis=0))
                axes.append(dict(metric, axis=name, fit1=rms[0], full=rms[1],
                                 estimate=rms[model], delta=rms[model]-rms[1]))


def run(out):
    outputs = [[], [], []]
    for folder in (out, out/'一致性'):
        lock = c.load(folder/'冻结.json')
        chosen = lock['scores']['selected']
        for stage in ('开发', '复验'):
            for i, item in enumerate(c.read(folder/stage/'轨迹.csv')):
                diagnose(folder/stage, item, chosen, outputs, 20261212+i)
    for filename, rows, count in zip(['逐轴.csv', '方向配对.csv', '窗诊断.csv'],
                                     outputs, [912,144,660], strict=True):
        c.require(len(rows) == count, "diagnostic coverage")
        c.csv_out(out/filename, rows)
    st = c.s.au.transfer.st
    card, _ = st._load(st.SOURCE)
    reference = Path(c.load(out/'冻结.json')['config']['source'])
    c.require(c.load(reference/'冻结.json')['urdf'] == card['urdf_sha256'], 'URDF changed')
    c.write(out/'模型依据.json', dict(URDF=card['urdf_sha256'], sr9=card['sr9_fixed_sha256'],
                                    sr8=card['sr8_frozen_sha256'], step_ns=card['step_ns'],
                                    parameters=c.base.config('fit1',0.),
                                    scoring_code=c.sha(Path(__file__))))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
