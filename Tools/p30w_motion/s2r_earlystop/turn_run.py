"""Offline brake-study replay on the original board clock and frozen SR9 full tape."""
import copy
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from s2r_pivot import free, fork, tapes
from s2r_pivot.compare import match, rms
from s2r_pivot.free import MS, STEP, require
from s2r_pivot.grip_stream import verify_model, URDF_DIGEST
from s2r_prefix import turns
from .turn_math import latest, seed, effects, FACTORS, full_angle, hold

HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_earlystop/turn'
PIVOT = HERE.parents[1]/'task_p30w_s2r_pivot/main/分轴/组合.csv'
PIN = 'e168c12147827f0f885723c8fe8acd87863725db038f0d34fed56259b8f1f02b'


def snapshots(w, init, sim, axes, dense, indices):
    copies = {}
    step = mj.mj_step
    n = 0

    def tap(m, d):
        nonlocal n
        if n in indices:
            copies[n] = copy.copy(d)
        step(m, d)
        n += 1

    with patch.object(mj, 'mj_step', tap):
        original = fork.replay(w, init, sim, axes)[0]
    np.testing.assert_array_equal(original, dense)
    require(set(copies) == set(indices), 'snapshot')
    return copies


def block(w, raw, event, at, delay, tx, u, axes, t, sim, dense, d, offset, prior):
    bound, end = at + offset*MS, at + 400*MS
    j, stop = t.searchsorted([bound, end])
    sel = t[j:stop]
    require(0 <= t[j]-bound < STEP and len(sel) == 2*(400-offset), 'half-ms grid')
    it, jt = raw['raw_imu_send_ns'], raw['send_ns']
    i, h = latest(it, bound, 10*MS), latest(jt, bound, 4*MS)
    order = [list(raw['joint_names']).index(n) for n in axes]
    gyro = raw['raw_imu'][i, 3:6]
    dq = raw['dq'][h, order]
    published = tapes.combined(t[:-1], delay, bound, sim, tx, u, 'all')
    np.testing.assert_array_equal(published[:j], sim[:j])
    # Held feedback and interpolated headings are used only for measurement.
    actual = raw['pose'][match(jt, sel, 4*MS)][:, order]
    omega = raw['raw_imu'][match(it, sel, 10*MS), 3:6]
    cuts = np.array([bound, bound+100*MS, end])
    ic = slice(it.searchsorted(bound)-1, it.searchsorted(end)+1)
    truth = turns.angles(it[ic], raw['raw_imu'][ic, 6:10], cuts)
    rows, wheels, parts = [], [], []
    tag = dict(event=event, offset_ms=offset)
    for mask in range(16):
        start = copy.copy(d)
        start.qvel[:] = seed(d.qvel, w.vi, gyro, dq, mask)
        tape = (published if mask & 8 else sim)[j:stop]
        x, tau, contact, mom = fork.replay(w, start, tape, axes)
        if mask == 0:
            np.testing.assert_array_equal(x, dense[j:stop+1])
            original = mom[0]
        quat = np.vstack((dense[j-1], x))[:, [4, 5, 6, 3]]
        pred = turns.angles(t[j-1:stop+1], quat, cuts)
        if offset == 0 and mask in (0, 8):
            require(abs(pred.sum()-prior[event, mask]) < 1e-10, 'pivot benchmark')
        delta = np.c_[x[:-1, 10:22], x[:-1, 38:42]] - actual
        impulse = contact.sum(0) * 0.0005
        closure = mom[1] - mom[0] - impulse[:, 1].sum()
        require(abs(closure) < 0.001, 'angular momentum closure')
        for n, axis in enumerate(axes[12:]):
            wheels.append(dict(**tag, mask=mask, axis=axis, vertical_ns=impulse[n, 0],
                               moment_nms=impulse[n, 1], dq_rmse=rms(delta[:, 12+n]),
                               drive_nms=tau[:, 12+n].sum()*0.0005))
        rows.append(dict(**tag, mask=mask, cut_ns=bound, grid_ns=t[j], gyro_ns=it[i], joint_ns=jt[h],
                         measured_deg=truth.sum(), predicted_deg=pred.sum(),
                         abs_error_deg=abs(pred.sum()-truth.sum()),
                         measured_first100_deg=truth[0], predicted_first100_deg=pred[0],
                         leg_rmse=rms(delta[:, :12]), wheel_rmse=rms(delta[:, 12:]),
                         gyro_z_rmse=rms(x[:-1, 9]-omega[:, 2]), initial_wz=x[0, 9],
                         logged_wz=gyro[2], initial_lz=mom[0], injected_lz=mom[0]-original,
                         final_lz=mom[1], ground_nms=impulse[:, 1].sum(), residual_nms=closure))
    cols = ['predicted_deg', 'abs_error_deg', 'injected_lz', 'ground_nms', 'final_lz']
    shap = {k: effects([row[k] for row in rows]) for k in cols}
    for n, key in enumerate(FACTORS):
        parts.append(dict(**tag, factor=key, **{k: v[n] for k, v in shap.items()}))
    return rows, wheels, parts


def worker(key):
    source = free.source(free.DEV if key in free.DEV else free.CHECK)
    k, raw, args, events = next(a for a in source if a[0] == key)
    job = free.inputs(k, raw, args, events, 'full')
    with patch.object(free, 'HERE', HERE):
        w, ref, delay, cuts = free.parent(*job)
    verify_model(w.model, args['names'])
    require(w.model.opt.timestep == 0.0005, 'step')
    axes = ref['axes']
    np.testing.assert_array_equal(axes, args['names'])
    require(free.sha(PIVOT) == PIN, 'old reference')
    with PIVOT.open(encoding='utf-8-sig') as f:
        prior = {(r['event'], 8 if int(r['mask']) else 0): float(r['total'])
                 for r in csv.DictReader(f) if r['lead'] == '0' and r['mask'] in ('0', '31')}
    result = []
    for event, init, t, dense in cuts:
        at, tx, u = job[3][event]
        sim = tapes.held(ref['tick'], ref['mit'], t[:-1], delay)
        indices = t.searchsorted([at, at+100*MS])
        copies = snapshots(w, init, sim, axes, dense, indices)
        for index, offset in zip(indices, (0, 100)):
            result.append(block(w, raw, event, at, delay, tx, u, axes, t, sim,
                                dense, copies[index], offset, prior))
        print('checked', event, flush=True)
    return result


def summarize(rows):
    summary = []
    for group in 'CD':
        for offset in (0, 100):
            subset = [r for r in rows if r['event'][0] == group and r['offset_ms'] == offset]
            base = [r['abs_error_deg'] for r in subset if not r['mask']]
            for mask in range(16):
                branch = [r for r in subset if r['mask'] == mask]
                require(len(branch) == 4, 'group')
                err = [r['abs_error_deg'] for r in branch]
                summary.append(dict(group=group, offset_ms=offset, mask=mask, n=len(branch),
                                    improved=int(np.sum(np.array(err) < base)),
                                    mae_deg=np.mean(err), max_deg=max(err),
                                    **{k: np.mean([r[k] for r in branch])
                                       for k in ['leg_rmse', 'wheel_rmse', 'gyro_z_rmse']}))
    return summary


def gyro_rows(rows):
    """At 100 ms compare SR9, one observer update, and raw body-z extrapolation."""
    result = []
    for event in free.EVENTS:
        selected = [r for r in rows if r['event'] == event and
                    (r['offset_ms'], r['mask']) in ((0, 0), (100, 0), (100, 1))]
        arms = {(r['offset_ms'], r['mask']): r for r in selected}
        if len(selected) != 3 or len(arms) != 3:
            raise ValueError('missing unique arm')
        full, base, gyro = arms[0, 0], arms[100, 0], arms[100, 1]
        for k in ('measured_deg', 'logged_wz', 'gyro_ns', 'cut_ns', 'grid_ns'):
            require(gyro[k] == base[k], 'same data')
        require(gyro['logged_wz'] == gyro['initial_wz'] and gyro['gyro_ns'] <= gyro['cut_ns']
                and gyro['cut_ns'] == full['cut_ns'] + 100*MS, 'gyro clock')
        row = dict(event=event, cut_ns=gyro['cut_ns'], gyro_ns=gyro['gyro_ns'],
                   logged_wz=gyro['logged_wz'], measured_deg=gyro['measured_deg'],
                   measured_full_deg=full['measured_deg'])
        for key, pred in [('sr9', base['predicted_deg']), ('gyro', gyro['predicted_deg']),
                          ('hold', hold(gyro['logged_wz']))]:
            whole = full_angle(full['predicted_first100_deg'], pred, full['measured_first100_deg'],
                               full['measured_deg'], row['measured_deg'])
            row[key+'_deg'] = pred
            row[key+'_abs_deg'] = abs(pred-row['measured_deg'])
            row[key+'_full_deg'] = whole
            row[key+'_full_abs_deg'] = abs(whole-row['measured_full_deg'])
        require(abs(row['sr9_full_deg']-full['predicted_deg']) < 1e-10, 'prefix')
        row['gain_deg'] = row['sr9_abs_deg']-row['gyro_abs_deg']
        row['vs_hold_deg'] = row['hold_abs_deg']-row['gyro_abs_deg']
        row['full_gain_deg'] = row['sr9_full_abs_deg']-row['gyro_full_abs_deg']
        result.append(row)
    return result


def run(out):
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(worker, ['D12', *free.DEV]))
    blocks = [b for group in results[1:]+results[:1] for b in group]
    rows, wheels, parts = [[x for b in blocks for x in b[i]] for i in range(3)]
    require(len(rows) == 256 and len(wheels) == 1024 and len(parts) == 64, 'coverage')
    stats = dict(urdf=URDF_DIGEST, references=free.REF, pivot=PIN, model='SR9 full',
                 hardware=False, independent_validation=False, masks=FACTORS,
                 branches=len(rows), wheel_rows=len(wheels), factors=len(parts),
                 max_abs_closure_nms=max(abs(r['residual_nms']) for r in rows),
                 max_gyro_age_ms=max(int(r['cut_ns']-r['gyro_ns']) for r in rows)/MS,
                 max_joint_age_ms=max(int(r['cut_ns']-r['joint_ns']) for r in rows)/MS,
                 summary=summarize(rows))
    out.mkdir(parents=True, exist_ok=False)
    for filename, data in [('分支', rows), ('轮轴', wheels), ('贡献', parts), ('陀螺', gyro_rows(rows))]:
        with (out/(filename+'.csv')).open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out/'统计.json').write_text(json.dumps(stats, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
