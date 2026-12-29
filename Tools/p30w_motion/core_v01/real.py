"""Causal 50 Hz playback against archived P30W D04–D07, with no live I/O."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from s2r import drive_filter, tilt_error, yaw
from s2r.identify import SHA, group

HERE = Path(__file__).resolve()
EXPERIMENT = Path(__file__).resolve().parents[3] / '实验'
SESSION = '手动双向三圈_20261212T100859Z'
MEASURED = EXPERIMENT / 'P30W_动作整理' / SESSION / '主操作段_原频率.npz'
BASELINE = EXPERIMENT / 'P30W_仿真训练' / SESSION / '原厂策略闭环'
TASK = HERE.parents[3] / 'unit_tests/task_p30w_core_v01/real'
ARCHIVES = {
    'first': 'b871d13e5a29c4b69e411adfa46ae3a76a3a910cec6b385d6ae8fc3aa5fd6ceb',
    'second': '3e776e3799f6cee5fde3f13787a694dea6440eb34435ae0800c8cd9c081bbdbb',
}
AXES = [f'{leg}_{joint}_joint' for joint in ('hip', 'thigh', 'calf', 'foot')
        for leg in ('FL', 'FR', 'RL', 'RR')]
MAX_MS = {'state': 4, 'target': 4, 'imu': 10, 'cmd': 100}
MS = 1_000_000


def check_clock(times, stream):
    dt = np.diff(times)
    if (times.dtype != np.int64 or times.ndim != 1 or not len(dt)
            or np.any(dt <= 0) or dt.max() > MAX_MS[stream] * MS):
        raise ValueError(f'{stream} invalid board timing')
    return dt


def check_values(values, stream):
    if not np.isfinite(values).all():
        raise ValueError(f'{stream} invalid data')
    if stream == 'state' and (np.any(values[:, :, 6]) or np.any(values[:, :, 5] != 4096)):
        raise ValueError('state motor error')
    if stream == 'target' and (np.any(np.diff(values[:, :, 6], axis=0) % 200 != 1)
                               or np.any(values[:, :, 3:6] < 0)):
        raise ValueError('target heartbeat discontinuity')
    if stream == 'imu' and np.any(np.all(np.diff(values, axis=0) == 0, axis=1)):
        raise ValueError('imu repeated packet, possible freeze')


def checked(path, digest):
    with path.open('rb') as f:
        if hashlib.sha256(f.read()).hexdigest() != digest:
            raise ValueError(f'wrong recording version: {path.name}')
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            return dict(z)


def prior(times, ticks):
    idx = times.searchsorted(ticks, side='right') - 1
    if idx.min() < 0:
        raise ValueError('no past sample')
    return idx


def attitude_check(imu, times):
    """Internal gyro/quaternion check at native rate, not independent ground truth."""
    quat = imu[:, 6:10]
    norm = np.linalg.norm(quat, axis=1)
    angle = yaw(quat)
    x, y, z, w = (quat/norm[:, None]).T
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = np.arcsin(np.clip(2*(w*y-z*x), -1., 1.))
    if np.any(abs(np.cos(pitch)) < 1e-6):
        raise ValueError('singular pitch')
    rate = (imu[:, 4]*np.sin(roll) + imu[:, 5]*np.cos(roll)) / np.cos(pitch)
    integral = np.cumsum((rate[:-1]+rate[1:]) * .5 * (np.diff(times)*1e-9))
    error = np.degrees(integral - (angle[1:] - angle[0]))
    return dict(max_norm_deviation=float(abs(norm-1).max()),
                max_yaw_step_deg=float(np.degrees(abs(np.diff(angle)).max())),
                final_delta_deg=float(error[-1]), peak_delta_deg=float(abs(error).max()))


def window(raw, pair):
    """Match the historical two-turn clock. Only speed is passed to rollout()."""
    source = group(raw, pair)
    ticks = source['board']
    report = {}
    selected = {}
    for stream in MAX_MS:
        times = raw[stream + '_board_ns']
        if np.any(np.diff(times) <= 0):
            raise ValueError(f'{stream} non-monotonic recording')
        idx = prior(times, ticks)
        span = slice(idx[0], idx[-1]+1)
        values = raw[stream][span]
        board_dt = check_clock(times[span], stream)
        check_values(values, stream)
        host_dt = np.diff(raw[stream + '_host_mono_ns'][span])
        report[stream] = dict(
            n=len(values), max_board_ms=float(board_dt.max()/MS),
            max_host_ms=float(host_dt.max()/MS),
            max_age_ms=float(np.max(ticks - times[idx])/MS),
            host_over_20ms_board_ns=times[span][1:][host_dt > 20*MS].tolist()
            if stream != 'cmd' else None,
        )
        if stream == 'imu':
            report[stream]['gyro_vs_orientation'] = attitude_check(values, times[span])
        selected[stream] = raw[stream][idx]
        selected[stream + '_ns'] = times[idx]
    names = list(raw['joint_names'])
    if sorted(names) != sorted(AXES) or list(raw['cmd_fields']) != ['x', 'y', 'yaw']:
        raise ValueError('unrecognized channels')
    order = [names.index(n) for n in AXES]
    command = selected['cmd'].copy()
    command[:, 2] = drive_filter(command[:, 2], scale=1.3, half=.2)
    if not np.array_equal(source['command'], selected['cmd'][:, 2]):
        raise ValueError('command timeline mismatch')
    arrays = dict(board_ns=ticks, edges_ns=source['edges'], axis_names=AXES,
                  request=selected['cmd'], requested_ns=selected['cmd_ns'],
                  u=command, imu=selected['imu'], imu_ns=selected['imu_ns'],
                  state=selected['state'][:, order], state_ns=selected['state_ns'],
                  target=selected['target'][:, order], target_ns=selected['target_ns'],
                  measured_yaw_rad=source['angle'])
    return arrays, report


def reference(name, arrays):
    old = checked(BASELINE / f'{name}_1.300_0.20.npz', ARCHIVES[name])
    if (not np.array_equal(old['board'], arrays['board_ns'])
            or not np.array_equal(old['axis_names'], AXES)
            or not np.allclose(old['real_angle'], arrays['measured_yaw_rad'], atol=1e-10, rtol=0)
            or old['sim'].shape != (len(old['board']), 42)):
        raise ValueError('unaligned original baseline')
    return old['sim']


def rms(v):
    return np.sqrt(np.mean(np.square(v), axis=0))


def motion_events(a, angle, wz):
    """Offsets relative to the first grid sample on/after each unfiltered request."""
    t = a['board_ns']
    stops = [a['edges_ns'][1, 0], t[-1]+1]
    out = []
    for (start, stop), end in zip(a['edges_ns'], stops):
        lo, off, hi = t.searchsorted([start, stop, end])
        sign = int(np.sign(np.median(a['request'][lo:off, 2])))

        def first(mask, count, left, zero):
            if len(mask) < count:
                return None
            runs = np.convolve(mask.astype(int), np.ones(count, int), 'valid')
            k = np.flatnonzero(runs == count)
            return float((t[left+k[0]]-zero) / MS) if k.size else None

        # 3 signed samples for onset and 5 near zero for initial rest, not a safety signal.
        onset = first(sign*wz[lo:off] > .045, 3, lo, start)
        rest = first(abs(wz[off:hi]) <= .05, 5, off, stop)
        trace = np.degrees(angle[lo:hi] - angle[lo])
        final = float(np.median(trace[-10:]))
        out.append(dict(sign=sign, onset_ms=onset, first_quiet_ms=rest,
                        last_200ms_quiet=bool(np.max(abs(wz[hi-10:hi])) <= .05),
                        release_deg=float(trace[off-lo]), end_deg=final,
                        peak_to_end_deg=float(np.max(sign*trace)-sign*final)))
    return out


def score(arrays, sim):
    """Pair simulated pre-step samples with the same archived board timestamps."""
    if sim.shape != (len(arrays['board_ns']), 42) or not np.isfinite(sim).all():
        raise ValueError('malformed simulation')
    quat = sim[:, [4, 5, 6, 3]]
    angles = yaw(quat)
    angles -= angles[0]
    yaw_delta = np.degrees(angles - arrays['measured_yaw_rad'])
    imu = arrays['imu']
    tilt = tilt_error(quat, imu[:, 6:10])
    gyro = sim[:, 7:10] - imu[:, 3:6]
    q_error = sim[:, 10:22] - arrays['state'][:, :12, 0]
    dq_error = sim[:, 26:42] - arrays['state'][:, :, 1]
    error = np.column_stack([q_error, dq_error[:, 12:]])
    e = rms(error)
    lean = np.degrees(np.arccos(np.clip(1 - 2*np.sum(quat[:, :2]**2, axis=1), -1, 1)))
    return dict(yaw_rmse_deg=float(rms(yaw_delta)),
                yaw_peak_delta_deg=float(abs(yaw_delta).max()),
                yaw_last_half_delta_deg=float(np.median(yaw_delta[-25:])),
                tilt_rmse_deg=float(rms(tilt)), tilt_peak_deg=float(tilt.max()),
                sim_lean_peak_deg=float(lean.max()), sim_z_min_m=float(sim[:, 2].min()),
                stable_proxy=bool(lean.max() < 45 and sim[:, 2].min() > .25),
                gyro_xyz_rmse_rad_s=rms(gyro).tolist(),
                leg_q_wheel_dq_rmse=e.tolist(),
                leg_q_wheel_dq_peak=abs(error).max(0).tolist(),
                all_dq_rmse_rad_s=rms(dq_error).tolist(),
                initial_delta_leg_q_wheel_dq=error[0].tolist(),
                initial_tilt_delta_deg=float(tilt[0]),
                worst_leg_rad=float(e[:12].max()), worst_wheel_rad_s=float(e[12:].max()),
                events=motion_events(arrays, angles, sim[:, 9]))


def observed_initial(a):
    # No absolute xy, base linear velocity, or height observed in the archive.
    return dict(q=a['state'][0, :, 0].copy(), dq=a['state'][0, :, 1].copy(),
                quat=a['imu'][0, [9, 6, 7, 8]].copy(), omega=a['imu'][0, 3:6].copy())


def rollout(commands, initial=None):
    """Autonomous world sees only the current speed request and optionally one initial state."""
    import mujoco as mj
    from .world import World

    robot = World()
    if list(robot.names) != AXES or not np.isclose(robot.period * robot.model.opt.timestep, .02):
        raise ValueError('unexpected simulation order or timing')
    if initial is None:
        for _ in range(80):
            robot.step(np.zeros(3))
    else:
        robot.reset(**initial)

    m, d = robot.model, robot.data
    # mj_step leaves sensors one physics substep behind. Refresh on an isolated state.
    probe = mj.MjData(m)
    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(m, spec))
    sim, acc, mit, adopted, inputs = [], [], [], [], []
    for u in commands:
        sim.append(np.r_[d.qpos[:7], d.qvel[3:6], d.qpos[robot.qi], d.qvel[robot.vi]])
        inputs.append(np.r_[robot.gyro, robot.down, robot.q_sample, robot.dq_sample])
        mj.mj_getState(m, d, buf, spec)
        mj.mj_setState(m, probe, buf, spec)
        mj.mj_forward(m, probe)
        acc.append(probe.sensor('body-linear-acceleration').data.copy())
        mit.append(robot.step(u.copy()))
        adopted.append(robot.controller.velocity.copy())
    return dict(sim=np.asarray(sim), acc=np.asarray(acc), mit=np.asarray(mit),
                accepted=np.asarray(adopted), inputs=np.asarray(inputs))


def latency_reference():
    """Independent archived same-MIT test only. Never attribute it to this controller."""
    files = {'reports': '9bf416dab7f812647ea0ce0d6e1090a7c6658918ed95533fb797d350e67c5221',
             'right_only/reports': 'adda25fd665831615293f848e7e385855e57b8eef03fafd326b4f8e8fa9091f9'}
    pairs = []
    for part, expected in files.items():
        src = BASELINE.parent / '物理回放/v1' / part / 'delays.csv'
        blob = src.read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError('archived timing reference changed')
        for row in csv.DictReader(blob.decode('utf-8-sig').splitlines()):
            if (row['group'] == 'holdout' and row['profile'] == 'ref_mu0.50_drag0.00_lag5'
                    and row['same_axis_signal_delta_ms']):
                pairs.append(row)
    return dict(source_sha256=files, same_mit_archived_only=pairs, core_verified_axes=[])


def metrics(a, sim):
    stats = score(a, sim['sim'])
    # Ignore the initial instant. Input torque is not observed at reset.
    stats['acc_xyz_rmse_m_s2'] = rms(sim['acc'][1:]-a['imu'][1:, :3]).tolist()
    stats['internal_command_change_count'] = int(np.sum(
        np.any(abs(sim['accepted']-a['u']) > 1e-8, axis=1)))
    return stats


LABEL = {'factory': '原厂存档', 'observed': '自主 · 实测初态', 'warm': '自主 · 预热'}
CASES = {'first': ('D04', 'D05'), 'second': ('D06', 'D07')}


def write_tables(out, pairs):
    with (out/'逐轴.csv').open('x', encoding='utf-8-sig', newline='') as f:
        tab = csv.writer(f)
        tab.writerow(['窗口', '模式', '轴', '指标', 'RMSE', '峰值绝对差', '角速度RMSE_rad_s',
                      '初始差', '本版同MIT启动时延'])
        for pair, data in pairs.items():
            for k, s in data['results'].items():
                for i, axis in enumerate(AXES):
                    tab.writerow(['+'.join(CASES[pair]), LABEL[k], axis,
                                  '腿位_rad' if i < 12 else '轮速_rad_s',
                                  s['leg_q_wheel_dq_rmse'][i], s['leg_q_wheel_dq_peak'][i],
                                  s['all_dq_rmse_rad_s'][i],
                                  s['initial_delta_leg_q_wheel_dq'][i], '未验证'])
    with (out/'起停.csv').open('x', encoding='utf-8-sig', newline='') as f:
        tab = csv.writer(f)
        tab.writerow(['动作', '来源', '方向', '起转_ms', '回零后首次低角速_ms', '末200ms低角速',
                      '回零时角度_deg', '末段角度_deg', '末段减实测_deg', '沿转向峰值到末段_deg'])
        for pair, data in pairs.items():
            for i, case in enumerate(CASES[pair]):
                observed = data['real_events'][i]
                events = [('实机', observed)] + [
                    (LABEL[k], s['events'][i]) for k, s in data['results'].items()]
                for label, e in events:
                    tab.writerow([case, label, '左' if e['sign'] > 0 else '右', e['onset_ms'],
                                  e['first_quiet_ms'], e['last_200ms_quiet'], e['release_deg'],
                                  e['end_deg'], e['end_deg'] - observed['end_deg'],
                                  e['peak_to_end_deg']])

    lines = ['# P30W 双向转向同窗核对', '',
             '实测为同一开发场次的两组连续左右转。原厂为已封存的仿真基准。本版逐拍仿真只读速度，'
             '实测初态组另读取第一帧关节位置、速度、姿态与角速度。高度由接地几何估算，平移速度置零。'
             '预热组与原厂均从各自静立姿态开始，预热 80 拍。首组开发时探查过速度斜率与摆腿修正，'
             '第二组也已查看。两组仅用于开发回归，均未做独立盲测。', '',
             '| 窗口 | 来源 | 偏航 RMSE ° | 重力方向 RMSE ° | 陀螺 XYZ RMSE rad/s | 最差腿位 rad | 最差轮速 rad/s |',
             '|---|---|---:|---:|---|---:|---:|']
    for pair, data in pairs.items():
        for k, s in data['results'].items():
            gyro = ' / '.join(f'{z:.3f}' for z in s['gyro_xyz_rmse_rad_s'])
            lines.append(f"| {'+'.join(CASES[pair])} | {LABEL[k]} | {s['yaw_rmse_deg']:.2f} | "
                         f"{s['tilt_rmse_deg']:.2f} | {gyro} | {s['worst_leg_rad']:.4f} | "
                         f"{s['worst_wheel_rad_s']:.3f} |")
    lines.extend(['', '## 角度与起停', '',
                  '| 动作 | 实测末段 ° | 原厂末段 ° | 自主实测初态 ° | 自主预热 ° | 实机起转 ms | 自主实测初态起转 ms |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for pair, data in pairs.items():
        for i, case in enumerate(CASES[pair]):
            obs = data['real_events'][i]
            events = [data['results'][k]['events'][i] for k in LABEL]
            vals = [f"{e['end_deg']:.2f}" for e in [obs] + events]
            vals += ['未测出' if e['onset_ms'] is None else f"{e['onset_ms']:.0f}"
                     for e in (obs, events[1])]
            lines.append('| ' + ' | '.join([case] + vals) + ' |')
    lines.extend(['', '## 解释与限制', '',
                  '- 原始三维仲裁两轴平移均为零。按历史流程用因果三角窗整形转向，半宽 0.20 s，比例 1.3，峰值 ±1.3 rad/s。保存原请求、整形值、自主内部值和 MIT 目标。',
                  '- 每对同一板时起止，换向不重置。角度以该方向原始指令起点为零，至下次反向或末次回零后 1.5 s 内的末 200 ms 取中位。D04 末段角速度未全程低于阈值，末段角不等于停稳角。偏航 RMSE 按整对起点归零后连续解缠，保留累计漂移。',
                  '- 板时原始间隔筛查限值依次为 IMU 10、关节 4、MIT 4、仲裁 100 ms。主机超过 20 ms 的时刻单列。相同板时前最新关节、陀螺与姿态用于评分，偏航沿用原厂离线评估的角度插值。实测初值均取过去的样本。加速度只在自主组记录，去掉无上拍力矩的第一点后比较。仿真接触、同步和传感器模型未经独立标定。',
                  '- 起转按目标方向角速度连续 3 拍大于 0.045 rad/s，回零后低速按连续 5 拍绝对值不超过 0.05 rad/s。采样 20 ms，空值为未辨识。这里只测机身转动，不能据此判断平移已停或验收 4 ms 电机启动时延。',
                  '- [逐轴误差](逐轴.csv) · [起停和角度](起停.csv) · [时标与分项](metrics.json)。历史同 MIT 物理回放的三条可匹配轮轴边沿仅供参考，本版闭环指令不同，16 轴同边沿时延均未验证。',
                  '- 以上为动作复现误差。控制器本身不同会改变目标、姿势和轨迹，不能把全部差值解释为仿真器物理误差。'])
    for pair, data in pairs.items():
        q = data['quality']
        counts = [str(len(q[k]['host_over_20ms_board_ns'])) for k in ('imu','state','target')]
        peak = q['imu']['gyro_vs_orientation']['peak_delta_deg']
        lines.append(f"- {'+'.join(CASES[pair])} 共 {data['ticks']} 拍。主机大于 20 ms 的 IMU、关节、MIT 间隔分别为 {' / '.join(counts)} 次。原频率陀螺按 ZYX 姿态换算后积分与解缠偏航最大差 {peak:.3f}°，同源检查无法排除共同漂移。")
    (out/'报告.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(out):
    import mujoco

    out.mkdir(parents=True, exist_ok=False)
    raw = checked(MEASURED, SHA)
    files = ('real.py', 'controller.py', 'world.py', 'plant.xml', 'plant.json',
             '../s2r/__init__.py', '../s2r/identify.py')
    def hashes():
        return {f: hashlib.sha256((HERE.parent/f).read_bytes()).hexdigest() for f in files}

    manifest = dict(utc=datetime.now(timezone.utc).isoformat(), session=SESSION,
                    measured_sha256=SHA, reference_sha256=ARCHIVES, versions=hashes(),
                    numpy=np.__version__, mujoco=mujoco.__version__,
                    timing=latency_reference(), pairs={})
    for i, name in enumerate(ARCHIVES):
        a, audit = window(raw, i)
        ref = reference(name, a)
        measured_events = motion_events(a, a['measured_yaw_rad'], a['imu'][:, 5])
        results = {'factory': score(a, ref)}
        trace = dict(a, factory_sim=ref)
        for key, initial in [('observed', observed_initial(a)), ('warm', None)]:
            sim = rollout(a['u'], initial)
            results[key] = metrics(a, sim)
            trace.update({key+'_'+k: v for k, v in sim.items()})
        path = out/(name+'.npz')
        np.savez_compressed(path, **trace)
        manifest['pairs'][name] = dict(quality=audit, ticks=len(ref),
            first_ns=int(a['board_ns'][0]), last_ns=int(a['board_ns'][-1]),
            real_events=measured_events, results=results,
            trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if manifest['versions'] != hashes():
        raise RuntimeError('input version changed during simulation, disregard outputs')
    write_tables(out, manifest['pairs'])
    (out/'metrics.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                allow_nan=False)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=TASK / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ'))
    folder = cli.parse_args().out
    run(folder)
    print(folder/'报告.md')
