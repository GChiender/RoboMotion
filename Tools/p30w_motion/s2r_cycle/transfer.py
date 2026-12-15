"""Frozen causal MIT regressors on two historical, aborted low-rate turns."""
from pathlib import Path
import json
import sys

import numpy as np

from . import forward as f
from .run_cycle import sha

FROZEN = '4c40064d6c23e0bf74b0582e54ea45b68ce140fb5e7e6947dc75e0676dfad3f8'
META = {
    '原地左转60度_003': '7f26c6e79e17d9cddd640b9cdb50535bbb73008da0c2927bcbccc33429d38fe5',
    '原地右转60度_002': '43ced6d7c78157932b887b8c65233cdd66e49589520349b66bd8cf03cb084d10',
}
URDF = '9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
FIELDS = ['position', 'velocity', 'effort', 'stiffness', 'damping', 'max_effort', 'heart']


def validate(w, names):
    if w['joint_names'].tolist() != names or len(set(names)) != 16:
        raise ValueError('axis order')
    if w['target_fields'].tolist() != FIELDS:
        raise ValueError('MIT fields')
    clocks = {}
    for key, prefix, limit in [('state', '', 4), ('raw_imu', 'raw_imu_', 10), ('raw_target', 'raw_target_', 4)]:
        clocks[key] = check_stream(w[prefix+'send_ns'], w[prefix+'mono_ns'], w[key+'_order'], limit)
    n = len(w['send_ns'])
    for key in ('q', 'dq', 'err_num', 'state_num'):
        if w[key].shape != (n,16) or not np.isfinite(w[key]).all():
            raise ValueError(key)
    cmd = w['raw_target']
    if (np.any(w['err_num'] != 0) or np.any(w['state_num'] != 4096)
            or cmd.shape != (len(w['raw_target_send_ns']), 16, 7)
            or not np.isfinite(cmd).all() or np.any(np.diff(cmd[:,:,6], axis=0) % 200 != 1)
            or not np.isfinite(w['raw_imu']).all()):
        raise ValueError('incomplete telemetry')
    return clocks


def check_stream(t, host, order, limit):
    if (t.dtype != np.int64 or host.dtype != np.int64 or host.shape != t.shape or order.shape != t.shape
            or np.any(np.diff(order) <= 0) or np.any(np.diff(host) < 0) or np.any(np.diff(host) > 20_000_000)):
        raise ValueError('clock or reception gap')
    f.clock(t, limit)
    return dict(n=len(t), board_gap_ms=float(np.diff(t).max()/1e6),
                host_gap_ms=float(np.diff(host).max()/1e6))


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError('hash changed '+str(path))
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
    return json.loads(path.read_text())


def predict(w, query, models):
    feat = f.taps(w['raw_target_send_ns'], f.select(w['raw_target']), query, f.LAGS)
    return {k:f.pred(model, feat) for k, model in models.items()}


def verdict(passed):
    return f'{len(passed)} 个模型与窗口组合中，{sum(n < 16 for n in passed)} 个有轴超线。'


def run(source, frozen, out):
    card = checked(frozen/'frozen.json', FROZEN)
    if (card['script_sha256'] != sha(Path(f.__file__)) or card['input_sha256'] != f.SHA
            or card['lags_ms'] != list(f.LAGS)):
        raise ValueError('model specification changed')
    models = {k:checked(frozen/(k+'.npz'), card['models'][k]) for k in ('own','all')}
    audit = dict(frozen_sha256=FROZEN, card=card, independent=False, tuning=False,
                 script_sha256=sha(Path(__file__)), inputs=str(source), models=str(frozen), runs={})
    axes = []
    lines = ['# 同机旧场转向诊断', '',
             '两条历史记录都来自同一旧场，目标角速度绝对值 0.18 rad/s，均中止过。两条记录已用于开发，'
             '本次仅推理，未调参。冻结模型只取各反馈板时之前 4–200 ms 的 MIT 历史，腿取位置，轮取速度。'
             '实测只参与打分。每个窗独立计算 RMSE，沿用腿 0.02 rad、轮 0.15 rad/s 的上限。', '',
             '|试次|窗口|反馈帧|模型|合格轴|最差腿 rad|最差轮 rad/s|',
             '|---|---|---:|---|---:|---:|---:|']
    arrays = {}
    for name, digest in META.items():
        meta = checked(source/(name+'.json'), digest)
        trial = meta['trial']
        if (trial['device'] != 'P30W-C0-HW0D3' or trial['urdf_sha256'] != URDF
                or trial['capture_id'] != meta['capture_id'] or trial['name'] != name):
            raise ValueError('device or capture mismatch')
        w = checked(source/(name+'.npz'), meta['native_sha256'])
        clocks = validate(w, card['axes'])
        result = trial['result']
        a, b = result['first_imu_board_ns'], result['last_imu_board_ns']
        tail = meta['tail']['window']['end_board_ns']
        if not (a < b <= tail <= min(w['send_ns'][-1],w['raw_target_send_ns'][-1])
                and tail < card['first_ns'][0] - 200_000_000
                and all(stamp in w['raw_imu_send_ns'] for stamp in (a,b))):
            raise ValueError('unsupported time window')
        info = dict(capture=meta['capture_id'], source_capture=trial['source_capture_id'],
                    board_ns=[a,b,tail], clocks=clocks, metadata_sha256=digest, native_sha256=meta['native_sha256'],
                    execution=trial['execution_status'], reason=result['reason'],
                    requested_rad_s=trial['schedule']['slow_yaw_rad_s'], scores={})
        audit['runs'][name] = info
        ix = (w['send_ns'] >= a) & (w['send_ns'] <= tail)
        ts = w['send_ns'][ix]
        pred = predict(w, ts, models)
        y = np.where(f.WHEEL, w['dq'][ix], w['q'][ix])
        arrays[name] = dict(board_ns=ts, measured=y, axes=w['joint_names'], **pred)
        for label, mask in [('动作',ts<=b), ('中段',(ts>=a+10**9)&(ts<b-10**9)), ('含尾窗',ts<=tail)]:
            info['scores'][label] = {}
            for key, values in pred.items():
                m = f.metrics(values[mask], y[mask])
                info['scores'][label][key] = m
                lines.append(f"|{name}|{label}|{m['samples']}|{key}|{m['passed']}/16|{m['max_leg']:.5f}|{m['max_wheel']:.5f}|")
                for j, axis in enumerate(card['axes']):
                    axes.append((name,label,key,axis,'rad/s' if f.WHEEL[j] else 'rad',
                                 m['rmse'][j],m['p95'][j],m['peak'][j],f.LIMIT[j],m['rmse'][j]<=f.LIMIT[j]))
    audit['verdict'] = verdict([m['passed'] for info in audit['runs'].values()
                                for part in info['scores'].values() for m in part.values()])
    lines += ['', audit['verdict'], '速度、方向、起始姿态及原厂策略可能同时变化，不能把性能下降全部归因于速度。', '', '动作窗按原试次首末 IMU 板时，中段去首尾各 1 秒，含尾窗延长至原归档观察终点。'
              '三窗互相重叠。own 为单轴输入，all 为联轴输入。超过任一逐轴限值即未通过该窗。'
              '模型看到了原厂闭环产生的指令，不能据此推断自身闭环能力、独立动力学或真实启动时延。']
    out.mkdir(parents=True, exist_ok=False)
    for name, values in arrays.items():
        np.savez_compressed(out/(name+'.npz'), **values)
    f.write(out/'scores.json', audit)
    f.table(out,'旧场逐轴.csv',['试次','窗口','模型','轴','单位','RMSE','P95','峰值','上限','达标'],axes)
    (out/'旧场诊断.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[6:18]))


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
