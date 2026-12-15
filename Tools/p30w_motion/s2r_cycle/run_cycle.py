"""Run all identification on turn pair one, freeze, then replay the second pair."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from s2r.native import trial
from s2r.contact import score
from s2r.identify import group, SHA, write
from .cycle import plant, choose

BASE = (0,0,0,.59,1.)
SAMPLED = (4,10,0,.59,1.)
COLUMNS = ['joint_age_ticks','imu_age_ticks','added_mit_ticks','hip_armature','wheel_damping']
CANDIDATES = [BASE,(4,0,0,.59,1.),(0,10,0,.59,1.)] + list(
    product([4],[10],[0,2,4,6,8,10],[.39,.49,.59,.69],[.5,.75,1.,1.25]))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate(job):
    path, out, split, params, keep = job
    with np.load(path) as src:
        raw = {k: src[k] for k in ('joint_names','turn_command_board_ns','state','imu','target','cmd',
                                     'state_board_ns','imu_board_ns','target_board_ns','cmd_board_ns')}
    data = group(raw, split)
    w = plant(params)
    targets = []
    original = w.step
    def trace(command):
        original(command)
        targets.append(w.previous.copy())
    w.step = trace
    row, arr = trial(data, raw, 1.3, .2, robot=w)
    row.update(params=params, split=split)
    arr['sim_mit'] = np.stack(targets)
    name = ('first','second')[split]
    if params == BASE:
        with np.load(out/'原厂策略闭环'/(name+'_1.300_0.20.npz')) as ref:
            np.testing.assert_array_equal(arr['board'],ref['board'])
            np.testing.assert_allclose(arr['sim'],ref['sim'],rtol=0,atol=1e-10)
    if keep:
        with (keep/(name+'_'+'_'.join(map(str, params))+'.npz')).open('xb') as f:
            np.savez_compressed(f, **arr)
    return score(row,arr,raw)


def run(path, out, dest):
    if sha(path) != SHA:
        raise ValueError('unknown input')
    dest.mkdir(parents=True)
    write(dest/'plan.json',dict(data_sha256=SHA,simulator=sha(Path(__file__).with_name('cycle.py')),
          script=sha(Path(__file__)),columns=COLUMNS,fit_pair=1,check_pair=2,grid=CANDIDATES,
          objective='stable then minimum s2r.contact.score comparison',physics_tick_ms=.5))
    with ProcessPoolExecutor(max_workers=8) as pool:
        first = list(pool.map(evaluate, ((path,out,0,v,None) for v in CANDIDATES)))
        selected = choose(first)
        frozen = dest/'frozen.json'
        write(frozen,dict(first=first,selected=selected))
        values = list(dict.fromkeys([BASE,SAMPLED,tuple(json.loads(frozen.read_text())['selected']['params'])]))
        def repeat(split):
            return list(pool.map(evaluate, ((path,out,split,v,dest) for v in values)))
        check = repeat(0)
        assert check == [first[CANDIDATES.index(v)] for v in values]
        second = repeat(1)
    write(dest/'check.json',dict(frozen_sha256=sha(frozen),first=check,second=second,independent=False))
    for row in check+second:
        print(row['split'],row['params'],[round(row[k],4) for k in ('comparison','yaw_rmse_deg',
            'worst_leg_rmse','worst_wheel_rmse','tilt_error_deg')],row['gyro_xyz_rmse'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
