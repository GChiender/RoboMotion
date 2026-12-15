"""Export per-group P30W trajectory and onset tables."""
import csv
from pathlib import Path

MODES = {'historical': '历史开发', 'exercise': '合成演练', 'calibration': '实机标定'}
MS = 1_000_000
JOINTS = [f'{leg}_{part}_joint' for leg in ('FL', 'RL', 'FR', 'RR')
          for part in ('hip', 'thigh', 'calf', 'foot')]
COMMON = '类别 试次 模型 阶段'.split()
ERRORS = COMMON + '起始偏移_ms 结束偏移_ms 通道 单位 样本数 RMSE 峰值绝对误差 峰值时刻_ms'.split()
DELAYS = (COMMON + '关节 指令板时_ns'.split()
          + [k+field for k in ('实测','仿真') for field in '状态 通道 时延_ms 下界_ms 上界_ms'.split()]
          + '实测减仿真_ms 差值下界_ms 差值上界_ms 样本4ms初筛 区间4ms初筛 未验证原因'.split())


def _channels(p):
    for wheel, key, unit in [(False, 'leg_rad', 'rad'), (True, 'wheel_rad_s', 'rad/s')]:
        names = [n for n in JOINTS if n.endswith('_foot_joint') == wheel]
        for name, value in zip(names, p[key], strict=True):
            yield name, unit, p['n_state'], value, None, None
    for axis, value in zip('xyz', p['gyro_rad_s'], strict=True):
        yield 'IMU_角速度_'+axis, 'rad/s', p['n_imu'], value, None, None
    for key, label in [('roll','横滚'), ('pitch','俯仰'), ('yaw','偏航'), ('gravity','重力方向')]:
        yield 'IMU_'+label, 'deg', p['n_imu'], p[key+'_rmse_deg'], None, None
    yield ('IMU_倾角', 'deg', p['n_imu'], p['tilt_rmse_deg'],
           p['tilt_peak_error_deg'], p['tilt_peak_error_ns']/MS)


def _comparison(row):
    pair = row['pair']
    if pair is not None:
        verdict = lambda passed: '通过' if passed else '未通过'
        return [pair['real_minus_sim_ms'], *pair['bracket_ms'], verdict(pair['sample_within_4ms']),
                verdict(pair['interval_within_4ms']), None]
    reasons = [label + row[key]['status'] for key, label in [('real','实测 '), ('sim','仿真 ')]
               if row[key]['status'] != 'estimated']
    if not reasons:
        same = row['real']['channel'] == row['sim']['channel']
        reasons.append('施力方向不一致或无法判定' if same else '响应通道不一致')
    return [None, None, None, '未验证', '未验证', '，'.join(reasons)]


def export_tables(out: Path, results: list[tuple[int, dict]], mode: str) -> None:
    """Preserve phase and joint identities. Times in the phase table are relative to rise."""
    if mode not in MODES:
        raise ValueError('unsupported scoring mode')
    errors, delays = [ERRORS], [DELAYS]
    for trial, result in results:
        for name, model in result['models'].items():
            group = [MODES[mode], trial, name]
            for phase, p in model['phases'].items():
                info = [*group, phase, p['start_ns']/MS, p['stop_ns']/MS]
                errors.extend([*info, *channel] for channel in _channels(p))
            for phase, edge in model['edges'].items():
                rows = {j['joint']: j for j in edge['joints']}
                if set(rows) != set(JOINTS) or len(edge['joints']) != len(JOINTS):
                    raise ValueError('expected one edge result per joint')
                for joint in JOINTS:
                    r = rows[joint]
                    line = [*group, phase, joint, r['command_ns']]
                    for trace in (r['real'], r['sim']):
                        line.extend([trace['status'], trace.get('channel'), trace.get('delay_ms'),
                                     *(trace.get('interval_ms') or [None, None])])
                    delays.append(line + _comparison(r))
    out.mkdir(parents=True, exist_ok=True)
    tables = [(out/'分阶段误差.csv', errors), (out/'逐轴时延.csv', delays)]
    for path, _ in tables:
        if path.exists():
            raise FileExistsError(path)
    for path, rows in tables:
        with path.open('x', encoding='utf-8-sig', newline='') as f:
            csv.writer(f).writerows(rows)
