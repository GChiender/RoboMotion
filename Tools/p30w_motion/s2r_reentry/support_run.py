"""Evaluate support shifts selected only from C. D remains a historical development check."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from . import support_math as m, support_stream as src


def windows(e, split, choices):
    for method, lag in choices.items():
        for start, stop in m.WINDOWS:
            take = m.mask(e, start, stop)
            tt = m.query(e, take, lag, method == 'anchor')
            real = e['real'][take]
            sim = m.sample(e['sim_t'], e['sim'], tt)
            err = sim - real
            yield dict(split=split, event=e['event'], method=method, lag_ms=lag,
                       start_ms=start, stop_ms=stop, n=len(real),
                       diag_real=real[:,0].mean(), diag_sim=sim[:,0].mean(),
                       diag_rmse=m.rms(err[:,0]), mit_rmse=m.rms(sim[:,0] - real[:,1]),
                       angular_rmse=m.rms(err[:,2]), contact_rmse=m.rms(sim[:,1] - real[:,0]),
                       gx_rmse=m.rms(err[:,3]), gy_rmse=m.rms(err[:,4]), gz_rmse=m.rms(err[:,5]),
                       gz_real=real[:,5].mean(), gz_sim=sim[:,5].mean(),
                       leg_rmse=m.rms(err[:,6:18]), wheel_rmse=m.rms(err[:,18:22]),
                       effort_rmse=m.rms(err[:,22:34]))


def phases(e, split):
    for a, b in [(-2300,-1300), (-1300,-300)]:
        take = m.mask(e, a, b)
        t = e['t'][take]
        x, y = e['real'][take], e['sim'][take]
        def calf(z):
            return (z[:,14]+z[:,17]-z[:,15]-z[:,16])/2
        for signal, obs, sim in [
                ('diag',x[:,0],y[:,0]), ('mit',x[:,1],y[:,0]),
                ('contact',x[:,0],y[:,1]), ('calf',calf(x),calf(y)),
                ('gx',x[:,3],y[:,3]), ('gy',x[:,4],y[:,4]), ('gz',x[:,5],y[:,5])]:
            yield dict(split=split, event=e['event'], signal=signal, start_ms=a, stop_ms=b,
                       **m.phase(t, obs, sim))


def error_share(cases):
    # This decomposition uses no alignment chosen from D. Only residuals
    # after prediction are projected, and only in the original time base.
    cols = [0, 3, 4, 5]
    sums = np.zeros((2,len(cols)))
    for e in cases:
        for a,b in [(-2300,-1300), (-1300,-300)]:
            mask = m.mask(e,a,b)
            err = e['sim'][mask][:,cols] - e['real'][mask][:,cols]
            sums += m.projected_energy(e['t'][mask], err)
    src.require(np.all(sums[1] > 0) and np.all(sums[0] <= sums[1] + 1e-8), 'invalid residual energy')
    return dict(zip(('diag','gx','gy','gz'), (sums[0]/sums[1]).tolist()))


def summarize(rows, choices):
    results = {}
    for split in ('C','D'):
        for method in choices:
            for a, b in m.WINDOWS:
                group = [r for r in rows if (r['split'],r['method'],r['start_ms'],r['stop_ms'])
                         == (split,method,a,b)]
                src.require(len(group) == len({r['event'] for r in group}) == 4, 'coverage')
                score = {k:m.rms([r[k] for r in group]) for k in group[0] if k.endswith('_rmse')}
                score['diag_means_rmse'] = m.rms([r['diag_sim']-r['diag_real'] for r in group])
                results.setdefault(split,{}).setdefault(method,{})[f'{a}_{b}'] = score
    return results


def as_csv(path, records):
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        for row in records:
            writer.writerow({k:round(float(x),9) if isinstance(x,(float,np.floating)) else x
                             for k,x in row.items()})


def as_json(path, content):
    with path.open('x', encoding='utf8') as f:
        json.dump(content, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def generate(out):
    out.mkdir()
    with ProcessPoolExecutor(2) as pool:
        dev = [e for batch in pool.map(src.capture, m.DEV) for e in batch]
    choices, folds, scores = m.select(dev)
    as_csv(out/'搜索.csv', scores)
    lock = out/'冻结.json'
    as_json(lock, dict(fit=[e['event'] for e in dev], choices_ms=choices, excluded_ms=folds,
                      grid_ms=2, rules=m.RULES, phase_hz=m.FREQUENCY, phase_min_r2=m.THRESHOLD,
                      scores_sha256=src.free.sha(out/'搜索.csv'),
                      telemetry_sha256={e['event']:e['sha'] for e in dev}))
    seal = src.free.sha(lock)
    print('Frozen from C',seal,choices,flush=True)
    # The D source is opened only after the C decisions have been written.
    check = src.capture('D12')
    src.require(seal == src.free.sha(lock), 'choice file changed')
    choices = json.loads(lock.read_text(encoding='utf8'))['choices_ms']
    rows, harmonics, evidence = [], [], {}
    for split, cases, expected in [('C',dev,m.DEV),('D',check,m.D)]:
        src.require(tuple(e['event'] for e in cases) == expected, 'unexpected events')
        for e in cases:
            name = e['event']
            rows.extend(windows(e,split,choices))
            harmonics.extend(phases(e,split))
            delta = (e['sim_at']-e['at'])/src.MS
            evidence[name] = dict(source_sha256=e['sha'], edge_ns=e['at'], sim_edge_ns=e['sim_at'],
                                  edge_error_ms=delta, n=len(e['t']),
                                  max_age_ms=float(max(e['t']-e['sim_t'])),
                                  original_gap_ms=float(max(np.diff(e['t']))),
                                  shifted_edge_error_ms={k:delta-v for k,v in choices.items() if k!='anchor'})
    metrics = summarize(rows, choices)
    for key,(a,b,col,_,_) in m.RULES.items():
        chosen, = [r for r in scores if r['method']==key and r['selected']]
        value = metrics['C'][key][f'{a}_{b}']['diag_rmse' if col==0 else 'gz_rmse']
        np.testing.assert_allclose(value, chosen['loss'], atol=1.e-10, rtol=0.)
    as_csv(out/'窗口.csv',rows)
    as_csv(out/'相位.csv',harmonics)
    as_json(out/'统计.json',dict(device='P30W-C0-HW0D3', model='SR9 full',
                                simulation_only=True, historical_development_only=True,
                                raw_load_comparison_sha256=src.HASH, frozen_sha256=seal, events=evidence,
                                harmonic_error_energy=dict(C=error_share(dev),D=error_share(check)),
                                sr9_reference_sha256=src.free.REF,
                                urdf_sha256=src.grip_stream.URDF_DIGEST, scores=metrics))
    print('Checked', len(rows),len(harmonics),len(scores),flush=True)


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
