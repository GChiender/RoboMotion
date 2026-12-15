"""Recheck native MIT observations against archived simulations, never robot APIs."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from joint_response import CONTROL, estimate_response

DEVICE = 'P30W-C0-HW0D3'
URDF = '9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
TURN = '手动双向三圈_20261212T100859Z'
RAW = '3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'
A = '步控_20261211T092739_087264209Z'
C = '步控_20261212T022002_376950376Z'
MS = 1_000_000
SIGN = 'command_effort_change_nm_at_baseline'


def compare(axis, real, sim):
    for item in real, sim:
        if item['status'] != 'estimated':
            return dict(reason=item['status'])
        if axis.endswith('_foot_joint') and item['channel'] != 'dq':
            return dict(reason='wheel_position_unusable')
    if real['channel'] != sim['channel']:
        return dict(reason='different_signal')
    if not real.get(SIGN, 0.) * sim.get(SIGN, 0.) > 0:
        return dict(reason='different_sign')
    r0, r1 = real['interval_ms']
    s0, s1 = sim['interval_ms']
    # Integer ns avoids a floating rounding decision on the inclusive 4 ms boundary.
    delta, lo, hi = [round(x * MS) / MS for x in (s1-r1, s0-r1, s1-r0)]
    return dict(reason='paired', delta_ms=delta, lo_ms=lo, hi_ms=hi,
                point_4ms=abs(delta) <= 4, interval_4ms=max(abs(lo), abs(hi)) <= 4)


def verify(t, stamp, trace):
    if trace['status'] != 'estimated':
        return
    k = int(t.searchsorted(trace['first_feedback_ns']))
    if (np.any(np.diff(t) <= 0) or k < 1 or k+2 >= len(t)
            or int(t[k]) != trace['first_feedback_ns']
            or int(t[k+2]) != trace['confirmation_ns']
            or [max(0, int(t[k-1])-stamp)/MS, (int(t[k])-stamp)/MS] != trace['interval_ms']
            or trace['delay_ms'] != trace['interval_ms'][1]):
        raise ValueError('native feedback clocks disagree')


def verify_release(w, axis, stamp, real, sim):
    """Recompute the observed side of every estimate on original publication clocks."""
    tx, st = w['raw_target_send_ns'], w['send_ns']
    j = w['joint_names'].tolist().index(axis)
    k = int(tx.searchsorted(stamp))
    if not 0 < k < len(tx) or tx[k] != stamp or np.any(np.diff(tx) <= 0):
        raise ValueError('MIT command time missing or ambiguous')
    commands = w['raw_target'][:, j, :6]
    fields = np.flatnonzero(abs(commands[k]-commands[k-1]) > 1e-9)
    if axis.endswith('_foot_joint'):
        _, v, ff, kp, kd, _ = commands[k]
        if kp or abs(ff + kd*v) <= 1e-9:
            raise ValueError('passive wheel')
    for side in real, sim:
        verify(st, stamp, side)
    if real['status'] == 'estimated':
        event = dict(changes=[dict(joint=axis, send_ns=stamp, field=CONTROL[fields[0]])], partial_after=True)
        measured = estimate_response(w, event)['joints'][0]['real']
        if measured != real:
            raise ValueError(f'real edge changed {axis} {stamp}: {measured} vs {real}')


class Audit:
    def __init__(self):
        self.hashes = {}
        self.rows = []
        self.rejected = {}
        self.names = None
        self.unique = {}

    def read(self, path, expected=None):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and expected != digest:
            raise ValueError(f'changed input {path}')
        self.hashes[str(path)] = digest
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as data:
                return dict(data)
        return json.loads(path.read_text())

    def bind(self, capture, path, sha):
        if capture['device'] != DEVICE or capture['urdf_sha256'] != URDF or capture['source_kind'] != 'real':
            raise ValueError('wrong hardware')
        self.w = w = self.read(path, sha)
        self.capture = capture['capture_id']
        if 'target_board_ns' in w:
            for key, dest in [('state', ''), ('target', 'raw_target_')]:
                w[dest+'send_ns'] = w[key+'_board_ns']
                w[dest+'mono_ns'] = w[key+'_host_mono_ns']
            w['raw_target'] = w.pop('target')
        names = list(map(str, w['joint_names']))
        if len(set(names)) != 16 or (self.names and names != self.names) or w['target_fields'][:6].tolist() != CONTROL:
            raise ValueError('changed native schema')
        self.names = names

    def record(self, action, test, profile, r, override=None):
        axis, stamp = r['joint'], r['command_ns']
        real, sim = r['real'], r['sim']
        if override:
            sim = dict(status=override)
        if stamp is not None:
            verify_release(self.w, axis, stamp, real, sim)
            key = (self.capture, axis, stamp)
            if self.unique.setdefault(key, real) != real:
                raise ValueError(f'inconsistent duplicates {key}')
        pair = compare(axis, real, sim)
        row = dict(action=action, test=test, profile=profile, capture=self.capture, axis=axis, command_ns=stamp)
        for label, trace in [('real', real), ('sim', sim)]:
            for k in ('status', 'channel', 'delay_ms', 'interval_ms', 'first_feedback_ns', 'confirmation_ns', SIGN):
                row[label+'_'+k] = trace.get(k)
        self.rows.append(dict(row, **pair))

    def scan(self, lab):
        c = lab/'P30W_运动采集'
        z = c/C/'离线仿真/跨场同指令验证_01'
        v = lab/'P30W_仿真训练'/TURN/'物理回放/v1'
        self.bind(self.read(c/TURN/'session.json'), lab/'P30W_动作整理'/TURN/'主操作段_原频率.npz', RAW)
        for mode, path in [('连续', v), ('右转重置', v/'right_only')]:
            for row in self.read(path/'reports/edges.json'):
                ref = row['interpreted']
                action = '手动'+ref['group']+'_'+ref['direction']
                self.record(action, mode, ref['profile'], row['original'], ref['sim_status']
                            if ref['sim_status'] != row['original']['sim']['status'] else None)
        frozen = self.read(z/'冻结复验/results.json')['results']
        for key, trial in frozen.items():
            if trial['audit']['issues']:
                self.rejected[key] = trial['audit']['issues']
        cycles = self.read(z/'连续坐站核验/cycles.json')
        for key in ('A', 'C', *sorted(k for k in frozen if k.startswith('原地'))):
            meta = self.read(z/'输入'/f'{key}.json')
            sid = self.read(c/(A if key == 'A' else C)/'session.json')
            self.bind(sid, z/'输入'/f'{key}.npz', meta['native_sha256'])
            if meta['capture_id'] != self.capture:
                raise ValueError('capture ID mismatch')
            if key == 'A':
                if cycles['input'] != meta:
                    raise ValueError('cycle inputs changed')
                for profile in ('factory', 'support'):
                    run = self.read(z/'卸力与髋轴复验'/f'A0-{profile}.json')
                    if run['input_sha256'] != meta['native_sha256'] or run['window']['issues']:
                        raise ValueError('unverified initial sit')
                    for phase, edges in run['edges'].items():
                        for row in edges['joints']:
                            self.record('A0_'+phase, '首次坐下', profile, row)
                for name, run in cycles['results'].items():
                    if run['integration']['issues']:
                        raise ValueError('cycle gap')
                    for profile, model in run['models'].items():
                        for phase, edges in model['edges'].items():
                            for row in edges['joints']:
                                self.record(name+'_'+phase, '坐站', profile, row)
            else:
                name = 'C-1-6s' if key == 'C' else key
                run = frozen[name]
                if run['input_sha256'] != meta['native_sha256'] or run['capture_id'] != self.capture or name in self.rejected:
                    raise ValueError('frozen input mismatch or gap')
                status = meta.get('trial', {}).get('execution_status', '起身前6秒')
                for profile, model in run['models'].items():
                    for row in model['response']['joints']:
                        self.record(name, status, profile, row)

    def export(self, dest):
        axes, groups = [], defaultdict(list)
        if len(self.rows) != len({(r['test'], r['action'], r['profile'], r['axis']) for r in self.rows}):
            raise ValueError('repeated axis per action and profile')
        for r in self.rows:
            groups[r['test'], r['profile']].append(r)
        for rows in groups.values():
            counts = Counter(r['axis'] for r in rows)
            if set(counts) != set(self.names) or len(set(counts.values())) != 1:
                raise ValueError('incomplete joint coverage')
        for axis in self.names:
            rows = [r for r in self.rows if r['axis'] == axis]
            real = {(r['capture'], r['command_ns']): r for r in rows if r['real_status'] == 'estimated'}
            paired = {(r['capture'], r['command_ns']) for r in rows if r['reason'] == 'paired'}
            sources = {}
            for label, tags in [('手动轮驱', ('连续', '右转重置')), ('卸力', ('首次坐下', '坐站')),
                                 ('中止转向', ('aborted',))]:
                samples = [r['real_delay_ms'] for r in real.values() if r['test'] in tags]
                sources[label+'_ms'] = ' / '.join(f'{v:.6f}' for v in samples)
            missing = sorted({r['real_status'] for r in rows if r['real_status'] != 'estimated'})
            axes.append(dict(axis=axis, real=len(real), any_pair=len(paired), **sources, excluded=' / '.join(missing)))
        summary = []
        for (test, profile), rows in groups.items():
            pairs = [r for r in rows if r['reason'] == 'paired']
            summary.append(dict(test=test, profile=profile, n=len(rows),
                                real=sum(r['real_status']=='estimated' for r in rows), pairs=len(pairs),
                                point=sum(r['point_4ms'] for r in pairs),
                                interval=sum(r['interval_4ms'] for r in pairs)))
        total = sum(r['real'] for r in axes)
        paired = sum(r['any_pair'] for r in axes)
        covered = sum(r['any_pair'] > 0 for r in axes)
        lines = [
            '# P30W-C0-HW0D3 同轴边沿复核',
            '',
            f'归档记录按来源采集、板时和关节去重，实机 {total} 次可辨识，其中 {paired} 次至少有一个模型可比，覆盖 {covered}/16 轴。'
            '此处仅统计覆盖，不择优合并误差。并发的多个关节并非多次独立试验。',
            '',
            '实机由原频率文件复算所有已估计边沿，使用 joint_response 的 30 ms 基线、6 倍缩放 MAD、'
            '位置 0.0015 rad 与速度 0.02 rad/s 下限、连续三帧确认。时延为板端首帧越阈时间减同轴 MIT 发布时间。'
            '全链路含耦合与反馈采样。轮只认主动驱动 dq。仿真沿用原回放，核对首帧及确认帧板时，不重新积分。'
            '拟配对的基线力矩跳变须同向且反馈通道一致。差值均为仿真减实机，区间取两端最保守差值。',
            '',
            '## 逐轴实测（毫秒）',
            '',
            '|轴|手动轮驱|坐稳卸力|中止转向|至少一种配对数|其他窗口缺测原因|',
            '|---|---|---|---|---:|---|']
        for r in axes:
            lines.append('|'+ '|'.join(str(r[k] or '—') for k in
                        ('axis','手动轮驱_ms','卸力_ms','中止转向_ms','any_pair','excluded'))+'|')
        lines += ['', '## 按模型单列', '',
                  '|试验|模型|实测|同向同通道|点差 ≤4 ms|整个区间落入 ±4 ms|',
                  '|---|---|---:|---:|---:|---:|']
        for row in summary:
            lines.append('|{test}|{profile}|{real}|{pairs}|{point}|{interval}|'.format(**row))
        lines += [
            '', '右转重置重复使用连续数据的右转实录，只考察局部初态。已跌倒的连续模拟拒绝配对。'
            '首次坐下是 A0，坐站是 A1–A3。卸力是失去刚度后的响应，不代表主动起步。'
            'aborted 表示动作未完成，只保留启动诊断。起身前 6 秒为 C 场。各模型重复使用同一实测，表格不可相加。',
            '', 'ambiguous_command 表示指令重叠，preexisting_motion 表示边沿前已运动，opposite_motion 表示反向在先，'
            'truncated 表示窗口截断，no_quiet_edge、no_quiet_drive_edge、no_eligible_edge_at_boundary 表示缺少合规边沿。'
            'B1 状态异常、B3 收包间隔越界、C 的 9 秒窗口存在缺口，排除详情见复核索引。'
            '范围限所列历史窗口，不涵盖全部历史原包。数据都用于过开发，仅作离线诊断。']
        result = dict(device=DEVICE, urdf=URDF, observed=total, any_pair=paired, covered=covered,
                      raw_rows=len(self.rows), groups=summary, rejected=self.rejected, sources=self.hashes,
                      code={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                            (Path(__file__), Path(__file__).parent.parent/'joint_response.py')})
        dest.mkdir(parents=True, exist_ok=False)
        for file, table in [('逐轴.csv', axes), ('逐边沿.csv', self.rows)]:
            with (dest/file).open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in table for k in r)))
                writer.writeheader()
                writer.writerows(table)
        (dest/'复核索引.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
        (dest/'同轴时延.md').write_text('\n'.join(lines)+'\n')
        print(total, paired, covered, len(self.rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lab', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    report = Audit()
    report.scan(args.lab)
    report.export(args.dest)
