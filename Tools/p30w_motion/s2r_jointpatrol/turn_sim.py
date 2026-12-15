"""Reintegrate actual SE2 histories through the stock SR9 policy and MuJoCo, offline."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys

import mujoco as mj
import numpy as np

from s2r_pivot import free
from s2r_pivot.free import phase, base, prior, require
from s2r_pivot.grip_stream import verify_model
from .turn_clock import Brake, asof, apply, MS, STEP

HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_jointpatrol/turn'
KEYS = (*free.DEV, 'D12')
PRIMARY = ('base', 'online', 'board', 'delay5')
D_ARMS = (*PRIMARY, 'first1', 'first2', 'first3')


def archive(key):
    return next(a for a in free.source(free.DEV if key in free.DEV else free.CHECK)
                if a[0] == key)


def arms(key):
    return D_ARMS if key == 'D12' else PRIMARY


def fingerprint(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def integrate(args, initial, arm, imu_clock, gyro, board=None):
    """No ground-truth event list, trajectory, recorded orientation or feedback input."""
    if arm not in D_ARMS or (arm == 'board') != (board is not None):
        raise ValueError('branch')
    limit = int(arm[-1]) if arm.startswith('first') else 0 if arm == 'base' else None
    phase.WORK = base.policy_clock.WORK = HERE
    clock = args['t']
    require(set(args) == {'cmd', 't', 'params', 'names'}, 'allowed command inputs')
    runner = phase.independent(args['cmd'], clock, base.old.LAG, args['params'])
    prior.install(runner, initial, 'full')
    w = runner.world
    verify_model(w.model, args['names'])
    require(w.model.opt.timestep == 0.0005 and np.all(runner.delay[:4] == 8) and
            not np.any(runner.delay[4:]), 'SR9 clock')
    # Monitor only emitted simulated commands unless explicitly running the board-clock control.
    brake = Brake((4 if board is not None else 10)*MS)
    idx = int(board[0].searchsorted(clock[0])) if board is not None else 0
    step = mj.mj_step
    history = np.empty((len(clock)*40, 42))
    ticks = []
    readings = []
    n = 0

    def tap(model, data):
        nonlocal n, idx
        now = int(clock[0]) + n*STEP
        if board is None:
            if idx < len(runner.targets):
                require(idx+1 == len(runner.targets) and runner.ticks[idx] == now, 'target clock')
                brake.push(now, runner.targets[idx][12:])
                idx += 1
        else:
            stamps, wheels = board
            while idx < len(stamps) and stamps[idx] <= now:
                brake.push(int(stamps[idx]), wheels[idx])
                idx += 1
        event = brake.poll(now)
        if event:
            order, switch, due = event
            update = limit is None or order <= limit
            old = data.qvel[3:6].copy()
            stamp = -1
            if update:
                i = asof(imu_clock, due, 5*MS if arm == 'delay5' else 0)
                stamp = int(imu_clock[i])
                apply(data.qvel, gyro[i])
            ticks.append([order, switch, due, now, int(update), stamp])
            readings.append(np.r_[old, data.qvel[3:6]])
        # The body-rate reset leaves positions, translational speed, joint PD and sensor
        # caches intact. The policy will next sample the newly integrated state on its own clock.
        history[n, :7] = data.qpos[:7]
        history[n, 7:10] = data.qvel[3:6]
        history[n, 10:26] = data.qpos[w.qi]
        history[n, 26:] = data.qvel[w.vi]
        step(model, data)
        n += 1

    with patch.object(mj, 'mj_step', tap):
        for _ in clock:
            runner.step(None)
    require(n == len(history) and np.isfinite(history).all() and brake.pending is None, 'rollout')
    return dict(history=history, mit=np.asarray(runner.targets), tick=runner.ticks,
                sensor=np.asarray(runner.log), shaped=runner.shaped, walk=runner.walking,
                events=np.asarray(ticks, dtype=np.int64), readings=np.asarray(readings))


def worker(job):
    folder, key, arm = job
    k, raw, args, labels = archive(key)
    with patch.object(prior.past, 'HERE', HERE):
        initial = prior.inputs('D1' if key == 'D12' else key, raw, args)
    board = None
    if arm == 'board':
        board = raw['raw_target_send_ns'], raw['raw_target'][:, 3::4, :6]
    data = integrate(args, initial, arm, raw['raw_imu_send_ns'], raw['raw_imu'][:, 3:6], board)
    ref = free.original(k, 'full')
    for col, name in [('tick', 'tick'), ('sensor', 'log'), ('shaped', 'shaped'), ('walk', 'walk')]:
        np.testing.assert_array_equal(data[col], ref[name])
    np.testing.assert_array_equal(data['events'][:, 1],
                                  list(labels.values()) if arm == 'board' else ref['switch'])
    if arm == 'base':
        np.testing.assert_array_equal(data['history'][::40], ref['x'])
        np.testing.assert_array_equal(data['mit'], ref['mit'])
    with (folder/(key+'_'+arm+'.npz')).open('xb') as f:
        np.savez(f, **data)
    print('integrated', key, arm, len(data['history']), int(data['events'][:, 4].sum()),
          fingerprint(data['history'], data['mit'])[:12], flush=True)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(folder, k, a) for k in reversed(KEYS) for a in arms(k)]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(worker, jobs))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
