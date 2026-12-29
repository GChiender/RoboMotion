"""Offline P30W capture B replay with an autonomous controller, no hardware path."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from s2r_floorframe.clock_b import PINS, lateral, pulses
from . import real
from .controller import CAP


SOURCES = {
    'cmd': ('cmd_t', 'cmd', 'cmd_mono_ns'),
    'state': ('send_ns', 'state', 'mono_ns'),
    'target': ('raw_target_send_ns', 'raw_target', 'raw_target_mono_ns'),
    'imu': ('raw_imu_send_ns', 'raw_imu', 'raw_imu_mono_ns'),
}
# Pinned default locomotion.yaml, velocity_command lines 2–6, read as data.
CONFIG = real.EXPERIMENT / ('P30W_can3_相机_20261210T055907Z/主板文件/share/'
                           'latentos_policy/robot/P30W/C0/HW0D3/locomotion/default/locomotion.yaml')
PIN = '1d53b7499271766e902f9395bba7d88341e04b21cff683899ac21f307da53e92'
TASK = real.TASK.parent/'translate'


def convert(raw):
    if not np.isfinite(raw).all() or raw.shape[1:] != (3,) or np.max(abs(raw)) > 1.000001:
        raise ValueError('SE2 input')
    scaled = raw * [1., .4, 1.3]
    scaled[scaled[:, 0] < 0, 0] *= .7
    return scaled, np.clip(scaled, -CAP, CAP)


def cut(r, spans, index):
    i, j = spans[index]
    onset, release = map(int, r['cmd_t'][[i, j]])
    end = release + 1000*real.MS
    if index+1 < len(spans):
        end = min(end, int(r['cmd_t'][spans[index+1][0]]))
    grid = np.arange(onset-200*real.MS, end, 20*real.MS, dtype=np.int64)
    names = r['joint_names'].tolist()
    if sorted(names) != sorted(real.AXES):
        raise ValueError('joint names')
    order = [names.index(n) for n in real.AXES]
    a = dict(board_ns=grid, axis_names=real.AXES)
    quality = {}
    for stream, (clock, values, host) in SOURCES.items():
        t = r[clock]
        if np.any(np.diff(t) <= 0):
            raise ValueError(f'{stream} order')
        idx = real.prior(t, grid)
        sl = slice(idx[0], idx[-1]+1)
        dt = real.check_clock(t[sl],stream)
        if max(grid-t[idx]) > real.MAX_MS[stream]*real.MS:
            raise ValueError(f'{stream} expired')
        real.check_values(r[values][sl],stream)
        lag = np.diff(r[host][sl])
        quality[stream] = dict(n=len(dt)+1, max_board_ms=float(dt.max()/real.MS),
                               max_host_ms=float(lag.max()/real.MS),
                               over20_ns=t[sl][1:][lag>20*real.MS].tolist() if stream!='cmd' else [])
        v = r[values][idx]
        a[stream] = v[:,order] if stream in ('state','target') else v
        a[stream+'_ns'] = t[idx]
    a['scaled'], a['u'] = convert(a['cmd'])
    a['onset_ns'], a['release_ns'], a['end_ns'] = onset, release, end
    return a, quality


def compare(a):
    sim = real.rollout(a['u'], real.observed_initial(a))
    y = sim['sim']
    qa, qb = y[:,[4,5,6,3]], a['imu'][:,6:]
    heading = real.yaw(qa)
    measured = real.yaw(qb)
    t = a['board_ns']
    start, stop = t.searchsorted([a['onset_ns'],a['release_ns']])
    delta = np.degrees(heading - heading[start] - measured + measured[start])
    dq = y[:,26:] - a['state'][:,:,1]
    err = np.column_stack([y[:,10:22]-a['state'][:,:12,0], dq[:,12:]])
    rms = real.rms(err)
    drift = y[-1,:2]-y[start,:2]
    c,s = np.cos(heading[start]),np.sin(heading[start])
    tilt = np.degrees(np.arccos(np.clip(1-2*np.sum(qa[:,:2]**2,axis=1),-1,1)))
    active = a['u'][start:stop]
    row = dict(ticks=len(t), onset_ns=a['onset_ns'], release_ns=a['release_ns'],
               post_ms=(a['end_ns']-a['release_ns'])/real.MS,
               duration_ms=(a['release_ns']-a['onset_ns'])/real.MS,
               raw_peak=abs(a['cmd']).max(0).tolist(),
               scaled_peak=abs(a['scaled']).max(0).tolist(),
               requested_peak=abs(active).max(0).tolist(),
               signed_mean=active.mean(0).tolist(),
               clipped_ticks=np.count_nonzero(a['u']!=a['scaled'],axis=0).tolist(),
               slew_ticks=np.count_nonzero(abs(sim['accepted']-a['u'])>1e-8,axis=0).tolist(),
               gyro_xyz=real.rms(y[:,7:10]-a['imu'][:,3:6]).tolist(),
               acceleration_xyz=real.rms(sim['acc'][1:]-a['imu'][1:,:3]).tolist(),
               tilt_rmse_deg=float(real.rms(real.tilt_error(qa,qb))),
               yaw_rmse_deg=float(real.rms(delta)), yaw_release_delta_deg=float(delta[stop]),
               max_sim_lean_deg=float(tilt.max()), min_sim_height_m=float(y[:,2].min()),
               sim_dx_dy_m=(np.array([[c,s],[-s,c]])@drift).tolist(),
               peak_leg_rmse=float(max(rms[:12])), peak_wheel_rmse=float(max(rms[12:])),
               per_axis=rms.tolist(), speed_rmse=real.rms(dq).tolist(),
               post_release_tail_speed_sim=float(np.linalg.norm(sim['accepted'][-1,:2])))
    return sim, row


def run(out):
    from mujoco import __version__ as version
    paths = [Path(__file__).with_name(f) for f in ('translate.py','real.py','controller.py',
                                                   'world.py','plant.xml','plant.json')]
    def versions():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != PIN:
        raise ValueError('motion profile changed')
    r, lateral_spans = lateral()
    spans = pulses(r['cmd'])
    out.mkdir(parents=True,exist_ok=False)
    labels = ['左移','左移','右移','左移','右移','短后退','前进兼右移','短后退']
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), mujoco=version, versions=versions(),
                raw={str(p):digest for p,digest in PINS.items()}, config=str(CONFIG),
                config_sha256=PIN, lateral_count=len(lateral_spans), axes=real.AXES, rows={})
    lines = ['# B 场平移与混合指令复核','',
             '每段按真实板时独立初始化。起动前 200 ms 取实测关节位置和速度、IMU 姿态和角速度，'
             '基座平移速度未知置零，之后仅读取速度指令。每段保留到回零后 1 秒或下一脉冲前。'
             '相邻窗可能重叠，均为历史开发数据。', '',
             '| 动作 | 指令秒 | 回零后秒 | 仿真 Δx / Δy m | 偏航 RMSE ° | 重力 RMSE ° | 最差腿位 rad | 最差轮速 rad/s | 限幅拍 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    table = [['动作','轴名','指标','RMSE','速度RMSE_rad_s']]
    for i,label in enumerate(labels):
        tag=f'B{i+1:02d}'
        try:
            a, quality = cut(r, spans, i)
        except ValueError as ex:
            meta['rows'][tag] = dict(rejected=str(ex))
            lines.append(f'| {tag} | 排除 {ex} | | | | | | | |')
            continue
        sim, row = compare(a)
        row.update(label=label, quality=quality)
        path = out/(tag+'.npz')
        np.savez_compressed(path,**a,**sim)
        row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta['rows'][tag]=row
        x,y=row['sim_dx_dy_m']
        lines.append(f"| {tag} {label} | {row['duration_ms']/1000:.2f} | {row['post_ms']/1000:.2f} | "
                     f"{x:+.3f} / {y:+.3f} | {row['yaw_rmse_deg']:.2f} | {row['tilt_rmse_deg']:.2f} | "
                     f"{row['peak_leg_rmse']:.3f} | {row['peak_wheel_rmse']:.3f} | {sum(row['clipped_ticks'])} |")
        for k,axis in enumerate(real.AXES):
            table.append([tag,axis,'腿位 rad' if k<12 else '轮速 rad/s',row['per_axis'][k],row['speed_rmse'][k]])
    lines.extend(['','- 坐标沿仿真指令起点的机头前方和左侧为正。位移只来自 MuJoCo，包含回零后续行。实机缺少独立位移，不能判断真实距离、横向串扰量或停距。短窗未必停稳。',
                  f'- [本台默认配置](<{CONFIG}#L2>)给出归一化仲裁的前、后、侧和偏航比例 1.0、0.7、0.4、1.3。本次按该比例推算速度，不复刻原厂 Ruckig 或步态切换，不能保证采集时该槽位恰好启用。自主上限 ±1.0 m/s 与 ±0.30 m/s，另有内部斜率约束。',
                  '- B07 的原始仲裁包含负侧向输入，并非纯直行。B08 只有约 100 ms 的后退请求。末点不等同停稳。真实指令、按比例转换、截断和实际采用指令分别存 cmd、scaled、u、accepted。各段 NPZ 含原始板时索引、观测与模拟目标。',
                  '- 板时以每 20 ms 前的最新值配对，按 IMU 10、反馈 4、MIT 4、仲裁 100 ms 的原始板时间隔筛选。主机超过 20 ms 的三路接收时刻另标记。偏航按指令起点相对角度解缠。每段全窗口评分。加速度跳过重置首帧。',
                  '- [逐轴结果](逐轴.csv)和[时钟、三轴陀螺、加速度、误差与限幅分项](metrics.json)。仅用实录对照自主策略，没有 B 场原厂仿真基准。'])
    if versions()!=meta['versions']:
        raise RuntimeError('source version changed')
    with (out/'逐轴.csv').open('x',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(table)
    (out/'报告.md').write_text('\n'.join(lines)+'\n')
    (out/'metrics.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return meta


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=TASK/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ'))
    folder=cli.parse_args().out
    run(folder)
    print(folder/'报告.md')
