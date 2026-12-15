"""Replay and summarize paired board feedback, inverse-effort estimates and simulator contacts."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from s2r_pivot import free, grip_stream
from .load_math import shares
from .load_stream import MS, series

BOUNDS = (-300, -100, 0, 100, 400)
COLUMNS = ('fl', 'fr', 'rl', 'rr', 'diag', 'left')


def mean(x):
    return float(np.mean(x))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def percentages(load):
    legs = shares(load)
    return np.column_stack([legs, legs[:, 0] + legs[:, 3], legs[:, 0] + legs[:, 2]])


def csv_write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def aggregate(s, signals, joints, comparisons):
    time = (s['t'] - s['at']) / MS
    pct = {k: percentages(v) for k, v in s['loads'].items()}
    if not all(np.isfinite(s[k]).all() for k in ('feedback', 'rate', 'sim_rate')):
        raise ValueError('nonfinite signal')
    for lo, hi in zip(BOUNDS, BOUNDS[1:]):
        mask = (time >= lo) & (time < hi)
        base = dict(event=s['name'], start_ms=lo, stop_ms=hi, n=int(mask.sum()))
        if not mask.any():
            raise ValueError('empty window')
        for axis, name in enumerate(s['axes']):
            e, p, a, v, u = s['feedback'][mask, axis].T
            joints.append(dict(**base, axis=name, effort=mean(e), mit_pd=mean(p), sim_actuator=mean(a),
                               effort_minus_pd_rmse=rms(e-p), effort_minus_sim_rmse=rms(e-a),
                               pd_minus_sim_rmse=rms(p-a), dq=mean(v), sim_dq=mean(u),
                               dq_rmse=rms(v-u)))
        for method, x in pct.items():
            vals = x[mask]
            signals.append(dict(**base, method=method,
                                **{k+'_pct': mean(v) for k,v in zip(COLUMNS, vals.T)},
                                negative_rows=int(np.any(vals[:, :4] < 0, axis=1).sum()),
                                diag_std_pp=float(vals[:,4].std())))
        r, sim, ct = [pct[k][mask] for k in ('real_static', 'sim_static', 'contact')]
        rate, sim_rate = s['rate'][mask], s['sim_rate'][mask]
        row = dict(**base, gyro_z=mean(rate), sim_gyro_z=mean(sim_rate),
                   gyro_z_rmse=rms(rate - sim_rate))
        for col, label in ((4, 'diag'), (5, 'left')):
            row.update({label+'_real': mean(r[:,col]), label+'_sim': mean(sim[:,col]),
                        label+'_contact': mean(ct[:,col]), label+'_bias': mean(sim[:,col]-r[:,col]),
                        label+'_rmse': rms(sim[:,col]-r[:,col])})
            for k in ('sim_static', 'sim_edge', 'sim_angular', 'real_mit', 'real_edge', 'real_angular'):
                ref = ct if k.startswith('sim_') else r
                row[label+'_'+k+'_rmse'] = rms(pct[k][mask,col] - ref[:,col])
        comparisons.append(row)


def crosscheck(rows):
    """Fit one diagonal offset on C only. Do not alter any physical model or history."""
    dev = [r for r in rows if r['event'] in free.DEV]
    offset = mean([r['diag_bias'] for r in dev])
    result = {'C_diagonal_offset_pp': offset}
    for name, group in [('C', dev), ('D', [r for r in rows if r['event'].startswith('D')])]:
        bias = np.array([r['diag_bias'] for r in group])
        result[name] = dict(diag_unadjusted_pp=rms(bias), diag_adjusted_pp=rms(bias - offset),
                            left_unadjusted_pp=rms([r['left_bias'] for r in group]),
                            diag_direction_disagreement=int(sum((r['diag_real']-50)*(r['diag_sim']-50) < 0
                                                               for r in group)),
                            windows=len(group))
        for label in ('diag', 'left'):
            for method in ('sim_static', 'sim_edge', 'sim_angular', 'real_mit', 'real_edge', 'real_angular'):
                metric = label+'_'+method+'_rmse'
                result[name][metric + '_pp'] = rms([r[metric] for r in group])
    return result


def main(out):
    if out.exists():
        raise FileExistsError(out)
    signals, joints, comparisons, receipts = [], [], [], {}
    for s in series():
        aggregate(s, signals, joints, comparisons)
        name = s['name']
        receipts[name] = dict(edge_ns=int(s['at']), samples=len(s['t']), source_sha256=s['source'],
                              max_sim_age_ms=float(max(s['t']-s['sim_t']) / MS),
                              max_feedback_gap_ms=float(max(np.diff(s['t'])) / MS))
        print(name, len(s['t']), flush=True)
    if set(receipts) != set(free.EVENTS) or (len(signals), len(joints), len(comparisons)) != (256, 512, 32):
        raise ValueError('incomplete event coverage')
    report = dict(device='P30W-C0-HW0D3', urdf_sha256=grip_stream.URDF_DIGEST,
                  rollout_manifest_sha256=free.REF, reference='full', evidence='historical_development_only',
                  events=receipts, window_check=crosscheck(comparisons))
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    out.mkdir()
    csv_write(out/'support.csv', signals)
    csv_write(out/'actuator.csv', joints)
    csv_write(out/'comparison.csv', comparisons)
    (out/'summary.json').write_text(text+'\n', encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
