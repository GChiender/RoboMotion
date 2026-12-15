"""Score the continuous histories after all integrations, without retiming any branch."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from s2r_pivot import free
from s2r_pivot.grip_stream import URDF_DIGEST
from s2r_prefix import score, turns
from s2r_passage.ground_math import span
from .turn_sim import KEYS, HERE, arms, fingerprint, archive, require, MS, STEP
from .turn_clock import asof, WAIT

OLD = HERE.parents[1]/'task_p30w_s2r_earlystop/turn/正式/陀螺.csv'
PIN = '5bd9fedb52f1fb03eae02ab80c9552def92937d69ff40a86d8925b09e0f76790'


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def records(path, key, arm):
    with np.load(path/(key+'_'+arm+'.npz')) as z:
        return dict(z)


def prefix(left, right, start, index):
    """Equal full physical histories until the altered brake. Tick at reset stays cached."""
    injected = int(right['events'][index, 3])
    at, rem = divmod(injected-int(start), STEP)
    require(rem == 0 and at > 0, 'reset grid')
    a, b = left['history'], right['history']
    np.testing.assert_array_equal(a[:at], b[:at])
    np.testing.assert_array_equal(a[at, :7], b[at, :7])
    np.testing.assert_array_equal(a[at, 10:], b[at, 10:])
    np.testing.assert_array_equal(a[at, 7:10], right['readings'][index, :3])
    np.testing.assert_array_equal(b[at, 7:10], right['readings'][index, 3:])
    delta = np.any(left['mit'] != right['mit'], axis=(1, 2))
    first = int(right['tick'][np.flatnonzero(delta)[0]])
    logs = right['sensor']
    sensor = int(logs[(logs[:, 0]*STEP+start) == first, 2].item())*STEP + int(start)
    require(injected < sensor < first, 'noncausal policy feedback')
    return (first-injected)/MS


def whole(meta, z, raw, args, axes):
    names = list(args['names'])
    t = args['t']
    x = z['history'][::40]
    joined = score.aligned(raw, dict(t=t, x=x, axes=names, tick=z['tick'], mit=z['mit']))
    delta = joined['sim']-joined['actual']
    g = joined['gyro']
    keep = np.abs(joined['offset']) <= 1.
    require(keep.any(), 'MIT sample support')
    mit = joined['mit'][keep]
    # Exclude the seeded opening frame. Match the previous 50 Hz held scoring convention.
    for j, axis in enumerate(names + ['gyro_x', 'gyro_y', 'gyro_z']):
        e = delta[1:, j] if j < 16 else g[1:, j-16]
        axes.append(dict(**meta, axis=axis, unit='rad' if j < 12 else 'rad/s', rmse=rms(e),
                         peak=max(abs(e)), bias=e.mean(),
                         mit_rmse=rms(mit[:, j, int(j >= 12)]) if j < 16 else None))
    heading = joined['yaw'][1:]
    return dict(**meta, start_ns=t[0], end_ns=t[-1], duration_s=(t[-1]-t[0])*1e-9,
                observations=len(t)-1, corrections=z['events'][:, 4].sum(),
                yaw_rmse_deg=rms(heading), yaw_peak_deg=max(abs(heading)),
                yaw_end_deg=heading[-1], tilt_deg=rms(joined['tilt'][1:]),
                gyro_rmse=rms(g[1:]), gyro_z_rmse=rms(g[1:, 2]),
                leg_rmse=rms(delta[1:, :12]), wheel_rmse=rms(delta[1:, 12:]),
                mit_leg_rmse=rms(mit[:, :12, 0]), mit_wheel_rmse=rms(mit[:, 12:, 1]),
                mit_paired=len(mit), mit_omitted=int((~keep).sum()), max_skew_ms=max(abs(joined['offset'])),
                state_sha=fingerprint(z['history']), mit_sha=fingerprint(z['mit']),
                sensor_sha=fingerprint(z['sensor']), se2_sha=fingerprint(z['shaped']))


def brakes(meta, raw, args, labels, z, reference, times, windows):
    steps = args['t'][0] + np.arange(len(z['history']))*STEP
    jt, it = raw['send_ns'], raw['raw_imu_send_ns']
    names = args['names']
    order = [list(raw['joint_names']).index(k) for k in names]
    h = z['history']
    origin = int(steps[0])
    arm = meta['arm']
    for i, (event, at) in enumerate(labels.items()):
        index, trigger, due, actual, enabled, stamp = z['events'][i]
        require(index == i+1 and due == trigger+WAIT and 0 <= actual-due < STEP, 'schedule')
        before, after = z['readings'][i].reshape(2, 3)
        reserve = 5*MS if arm == 'delay5' else 0
        if enabled:
            select = asof(it, due, reserve)
            require(stamp == it[select] and stamp <= at+WAIT, 'future sample')
            np.testing.assert_array_equal(after, raw['raw_imu'][select, 3:6])
        else:
            require(stamp == -1, 'unexpected injection')
            np.testing.assert_array_equal(before, after)
        tag = dict(**meta, event=event)
        times.append(dict(**tag, ordinal=index, enabled=enabled, board_switch_ns=at, trigger_ns=trigger,
                          trigger_delta_ms=(trigger-at)/MS, due_ns=due, applied_grid_ns=actual,
                          round_ms=(actual-due)/MS, imu_ns=stamp if enabled else None,
                          age_ms=(due-stamp)/MS if enabled else None,
                          **{f'{prefix}_{axis}': value for prefix, v in [('before', before), ('after', after)]
                             for axis, value in zip('xyz', v)}))
        bounds = np.array([origin, at, at+WAIT, at+400*MS])
        ix = span(it, origin, bounds[-1], 10*MS)
        real = turns.angles(it[ix], raw['raw_imu'][ix, 6:10], bounds)
        model = turns.angles(steps, h[:, [4, 5, 6, 3]], bounds)
        err = model - real
        if arm == 'base':
            for k, v in [('measured_full_deg', real[1:].sum()), ('sr9_full_deg', model[1:].sum())]:
                require(abs(float(reference[event][k])-v) < 1e-9, 'old pivot mismatch')
        q = (steps >= at) & (steps < at+400*MS)
        obs = h[q]
        ji = jt.searchsorted(steps[q], 'right')-1
        ii = it.searchsorted(steps[q], 'right')-1
        require(q.sum() == 800 and max(steps[q]-it[ii]) <= 10*MS and
                max(steps[q]-jt[ji]) <= 4*MS, 'brake coverage')
        d = np.c_[obs[:, 10:22], obs[:, 38:42]]-raw['pose'][ji][:, order]
        omega = obs[:, 7:10] - raw['raw_imu'][ii, 3:6]
        windows.append(dict(**tag, measured_deg=real[1:].sum(), predicted_deg=model[1:].sum(),
                            signed_deg=err[1:].sum(), abs_deg=abs(err[1:].sum()),
                            post300_abs_deg=abs(err[2]), first100_error_deg=err[1],
                            entry_error_deg=err[0], cumulative_deg=err.sum(),
                            gyro_rmse=rms(omega), gyro_z_rmse=rms(omega[:, 2]),
                            leg_rmse=rms(d[:, :12]), wheel_rmse=rms(d[:, 12:])))


def attribution(windows, key, labels, delays, reference):
    rows = []
    for j, event in enumerate(labels):
        variants = {r['arm']: r for r in windows if r['event'] == event}
        base = variants['base']['abs_deg']
        online = variants['online']['abs_deg']
        previous = 'base' if j == 0 else 'first'+str(j)
        prev = variants[previous]['abs_deg']
        old = float(reference[event]['gyro_full_abs_deg'])
        require(abs(variants[previous]['entry_error_deg']-variants['online']['entry_error_deg'])
                < 1e-9, 'pre-event common trajectory')
        rows.append(dict(sequence=key, event=event, base_deg=base, online_deg=online, inherited_deg=prev,
                         prior_gain_deg=base-prev, current_gain_deg=prev-online, net_gain_deg=base-online,
                         board_deg=variants['board']['abs_deg'], delay5_deg=variants['delay5']['abs_deg'],
                         old_tape_deg=old, first_mit_change_ms=delays[j]))
    return rows


def summary(rows, whole):
    result = []
    for batch in 'CD':
        group = [r for r in rows if r['event'][0] == batch]
        require(len(group) == 4, 'group')
        keys = ['base_deg', 'online_deg', 'board_deg', 'delay5_deg', 'old_tape_deg']
        result.append(dict(group=batch, n=4,
                           **{k: np.mean([r[k] for r in group]) for k in keys},
                           improved=sum(int(r['net_gain_deg'] > 0) for r in group),
                           whole_yaw_improved=sum(int(r['yaw_rmse_deg'] < next(b['yaw_rmse_deg'] for b in whole
                                  if b['sequence']==r['sequence'] and b['arm']=='base'))
                                  for r in whole if r['sequence'][0]==batch and r['arm']=='online')))
    return result


def run(path, out):
    require(free.sha(OLD) == PIN, 'old gyro reference')
    with OLD.open(encoding='utf-8-sig') as f:
        reference = {r['event']: r for r in csv.DictReader(f)}
    results, axes, times, windows, effects = [], [], [], [], []
    for key in KEYS:
        k, raw, args, labels = archive(key)
        clock = args['t']
        package = {arm: records(path, k, arm) for arm in arms(key)}
        for arm, z in package.items():
            meta = dict(sequence=k, arm=arm)
            results.append(whole(meta, z, raw, args, axes))
            brakes(meta, raw, args, labels, z, reference, times, windows)
        n = len(labels)
        for arm in ('board', 'delay5'):
            prefix(package['base'], package[arm], clock[0], 0)
        delays = []
        for index in range(n):
            prev = 'first'+str(index) if index else 'base'
            delays.append(prefix(package[prev], package['online'], clock[0], index))
        effects.extend(attribution(windows, k, labels, delays, reference))
        print('verified', k, len(package), 'branches', flush=True)
    require([len(x) for x in (results, axes, times, windows, effects)] == [23, 437, 44, 44, 8], 'cardinality')
    metadata = dict(hardware=False, independent_validation=False, urdf=URDF_DIGEST, references=free.REF,
                    prior=PIN, lag_us=free.base.old.LAG, dt_ns=STEP, n=len(results), events=len(effects),
                    summary=summary(effects, results))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('全程', results), ('逐轴', axes), ('时钟', times), ('制动', windows), ('归因', effects)]:
        with (out/(name+'.csv')).open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/'统计.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
