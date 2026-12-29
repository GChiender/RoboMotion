"""Same board-time pose events, independent free-base dynamics. No transport."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import mujoco as mj
from .world import World

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / 'unit_tests/task_p30w_core_v01/posture'
SOURCE = (Path(__file__).resolve().parents[3] / '实验/P30W_运动采集' /
          '步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01')
DATA = SOURCE / '输入/A.npz'
CYCLES = SOURCE / '连续坐站核验/cycles.json'
PINS = {DATA: '5f8fa3739b2ce7965c5d58d29752b9a4d69fe9545c8fdc2a50a2f7485f1faa6d',
        CYCLES: 'd3c9bddc51674afcbeff8cb8e7d11ef2659c251eb04c58b580a898241f572f7b'}
PERIOD = 20_000_000
SUB = 500_000


def requests(sit, end):
    return ['stand' if t < sit else 'sit' for t in range(0, end, PERIOD)]


def issue(t, cap):
    if len(t) < 2:
        return 'missing'
    d = np.diff(t)
    if d.min() <= 0:
        return 'clock'
    if d.max() > cap*1_000_000:
        return 'gap'
    return None


def down(wxyz):
    w, x, y, z = (wxyz / np.linalg.norm(wxyz, axis=1, keepdims=True)).T
    return np.column_stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1))


def simulate(q, dq, quat, gyro, modes):
    world = World()
    world.reset(q=q, dq=dq, quat=quat/np.linalg.norm(quat), omega=gyro)
    world.controller.fold = 1.
    # q/dq are sampled after integration. The MuJoCo sensors describe the
    # beginning of that same integration substep (Euler/Newton).
    states = [np.r_[q, dq]]
    imu, targets, folds = [], [], []

    def observe(_, d):
        states.append(np.concatenate((d.qpos[world.qi], d.qvel[world.vi])))
        imu.append(d.sensordata.copy())

    world.contact_callback = observe
    for mode in modes:
        targets.append(world.step([0., 0., 0.], mode=mode))
        folds.append(world.controller.fold)
    return np.asarray(states), np.asarray(imu), np.asarray(targets), np.asarray(folds)


def rms(delta):
    return np.sqrt(np.mean(delta**2, axis=0))


def one(dest, label, event, data):
    edges = np.array(event['phase_board_ns'][:4], dtype=np.int64)
    start, _, sit, end = edges
    meta = dict(phase_board_ns=edges.tolist(), quality={},
                pre_issues=event['pre_2s']['issues'], post_issues=event['post_2s']['issues'],
                issues=list(event['integration']['issues']))
    windows = {}
    for key, cap in [('send_ns', 4), ('raw_imu_send_ns', 10), ('raw_target_send_ns', 4)]:
        t = data[key]
        a, b = np.searchsorted(t, [start, end])
        if a < 1 or b >= len(t):
            raise ValueError('missing bracketing samples')
        ts = t[a-1:b+1]
        windows[key] = slice(a, b)
        meta['quality'][key] = dict(n=int(b-a), max_ms=float(np.diff(ts).max()/1e6),
                                    prefix_age_ms=float((start-ts[0])/1e6))
        problem = issue(ts, cap)
        if problem:
            meta['issues'].append(key+':'+problem)
    if not event['mit_sequence_ok']:
        meta['issues'].append('mit_sequence')
    j, i = windows['send_ns'], windows['raw_imu_send_ns']
    if data['err_num'][j.start-1:j.stop].any():
        meta['issues'].append('joint_error')
    if meta['issues']:
        return meta, []
    names = list(data['joint_names'])
    order = [names.index(name) for name in World.names]
    imu = data['raw_imu']
    initial = imu[i.start-1]
    modes = requests(int(sit-start), int(end-start))
    states, sensors, mit, fold = simulate(
        data['q'][j.start-1, order], data['dq'][j.start-1, order],
        initial[[9, 6, 7, 8]], initial[3:6], modes)
    tj = data['send_ns'][j] - start
    ti = data['raw_imu_send_ns'][i] - start
    real = np.column_stack((data['q'][j][:, order[:12]], data['dq'][j][:, order[12:]]))
    sim = states[tj//SUB][:, [*range(12), *range(28, 32)]]
    raw = imu[i][:, [9, 6, 7, 8, 3, 4, 5, 0, 1, 2]]
    pred = sensors[ti//SUB]
    if not all(np.isfinite(a).all() for a in (real, sim, raw, pred)):
        raise ValueError('nonfinite trajectory')
    tilt = np.degrees(np.arccos(np.clip((down(raw[:, :4])*down(pred[:, :4])).sum(1), -1., 1.)))
    meta.update(sit_lag_ms=(modes.index('sit')*PERIOD-int(sit-start))/1e6,
                final_fold=float(fold[-1]), min_fold=float(fold.min()))
    np.savez_compressed(dest/(label+'.npz'), joint_t_ns=tj, imu_t_ns=ti, reference=real,
                        simulated=sim, reference_imu=raw, simulated_imu=pred,
                        gravity_error_deg=tilt, names=World.names, modes=modes,
                        sim_mit=mit, sim_fold=fold, initial_state=states[0], imu_init=initial)
    rows = []
    for phase, lo, hi in [('all', start, end), *zip(('rise','hold','sit'), edges[:-1], edges[1:])]:
        js = (tj >= lo-start) & (tj < hi-start)
        ii = (ti >= lo-start) & (ti < hi-start)
        errors = rms(sim[js]-real[js])
        row = dict(trial=label, phase=phase, duration_s=(hi-lo)/1e9,
                   n_state=int(js.sum()), n_imu=int(ii.sum()),
                   worst_leg_rad=max(errors[:12]), worst_wheel_rad_s=max(errors[12:]),
                   gravity_rmse_deg=rms(tilt[ii]), gravity_peak_deg=max(tilt[ii]))
        row.update(zip(World.names, errors))
        row.update(zip(('wx','wy','wz','ax','ay','az'), rms(pred[ii, 4:]-raw[ii, 4:])))
        rows.append(row)
    return meta, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    now = datetime.now(timezone.utc)
    parser.add_argument('--out', type=Path, default=DEST/now.strftime('run_%Y%m%dT%H%M%S%fZ'))
    dest = parser.parse_args().out
    for path, expected in PINS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed archive {path.name}')
    dest.mkdir(parents=True)
    results = json.loads(CYCLES.read_text())['results']
    report = dict(utc=now.isoformat(), mujoco=mj.__version__, hardware=False,
                  inputs={p.name:v for p,v in PINS.items()}, trials={},
                  code={n: hashlib.sha256((HERE/n).read_bytes()).hexdigest()
                        for n in ('controller.py','world.py','plant.xml','plant.json','posture.py')})
    rows = []
    with np.load(DATA, allow_pickle=False) as s:
        data = {k:s[k] for k in ('joint_names','q','dq','err_num','raw_imu',
                                 'send_ns','raw_target_send_ns','raw_imu_send_ns')}
    for name in ('A1', 'A2', 'A3'):
        meta, scored = one(dest, name, results[name], data)
        report['trials'][name] = meta
        rows.extend(scored)
        print(name, 'phases', len(scored), 'issues', meta['issues'])
    if rows:
        with (dest/'errors.csv').open('x', encoding='utf-8-sig', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (dest/'quality.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(dest)
    return 0 if len(rows) == 12 else 1


if __name__ == '__main__':
    raise SystemExit(main())
