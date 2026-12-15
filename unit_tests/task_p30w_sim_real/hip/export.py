"""Recalculate SR8 errors and timing brackets on the saved board-clock grids."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

MS = 1_000_000
LABEL = dict(baseline='SR7 基线', inertia='后髋加惯量', damping='后髋加阻尼',
             all_hips='四髋加惯量', inertia_half='后髋加惯量半步长')
PHASE = dict(rise='起身', hold='站姿保持', sit='坐下', release='卸力 0–300 ms',
             late='卸力 300–1200 ms', turn='中止转向', rise6='起身前 6 秒')
STATUS = dict(estimated='确认越阈', preexisting_motion='已有运动', ambiguous_command='连续指令',
              no_eligible_edge_at_boundary='无合格独立驱动边沿', truncated='窗内未确认',
              opposite_motion='先反向', phase_boundary='确认跨段', no_effective_change='无有效力矩变化')
KEY = ['窗口','模型代码','条件','阶段']
HEADERS = {
    '分段总表': KEY + ['状态帧','IMU帧','综合腿位RMSE rad','最差腿位RMSE rad','最差腿轴',
                       '综合轮速RMSE rad/s','最差轮速RMSE rad/s','最差轮轴','倾角RMSE度','倾角峰差度',
                       '重力方向RMSE度','横滚RMSE度','俯仰RMSE度','航向RMSE度',
                       '陀螺X RMSE rad/s','陀螺Y RMSE rad/s','陀螺Z RMSE rad/s'],
    '16轴误差': KEY + ['关节','指标','RMSE'],
    '16轴响应': KEY + ['关节'] + [p+s for p in ['实机','仿真'] for s in
             ['状态','通道','越阈ms','下界ms','上界ms']] + ['实机减仿真ms','差值下界ms','差值上界ms','采样差区间±4ms初筛'],
    '后髋行程': KEY[:3] + ['关节','有向位置阈值rad','实机首帧ms','仿真首帧ms','仿真减实机ms','三帧确认状态',
                         '位置RMSE rad','速度RMSE rad/s','力矩RMSE N·m'],
    '转向制动': KEY[:3] + ['试次状态','实机末角度','仿真末角度','仿真减实机度','实机回零后变化度',
                         '仿真回零后变化度','回摆方向','航向RMSE度','实机倾角峰值度','仿真倾角峰值度','筛除原因']
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p, expected=None):
    if expected is not None and sha(p) != expected:
        raise ValueError(f'changed file {p}')
    return json.loads(p.read_bytes())


def check(ok, where):
    if not ok:
        raise ValueError(f'inconsistent evidence: {where}')


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=False)


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def response(row, clock, start, stop):
    a, b = row['real'], row['sim']
    info = []
    for x in (a,b):
        info += [STATUS[x['status']], x.get('channel'), x.get('delay_ms'), *(x.get('interval_ms') or [None,None])]
        if x['status'] != 'estimated':
            continue
        k = int(clock.searchsorted(x['first_feedback_ns']))
        check(row['command_ns'] == start and k+2 < len(clock) and start <= clock[k] <= clock[k+2] < stop, row)
        check(clock[k] == x['first_feedback_ns'] and clock[k+2] == x['confirmation_ns'], row)
        lo = max(0, int(clock[k-1])-start)/MS if k else 0.
        hi = (int(clock[k])-start)/MS
        equal([*x['interval_ms'], x['delay_ms']], [lo, hi, hi])
    pair = row['pair']
    effort = 'command_effort_change_nm_at_baseline'
    ok = (a['status'] == b['status'] == 'estimated' and a['channel'] == b['channel']
          and a[effort]*b[effort] > 0)
    check((pair is not None) == ok, row)
    if not ok:
        return info + [None, None, None, '未验证']
    r0, r1 = a['interval_ms']
    s0, s1 = b['interval_ms']
    diff, low, high = r1-s1, r0-s1, r1-s0
    equal([pair['real_minus_sim_ms'], *pair['bracket_ms']], [diff, low, high])
    within = max(abs(low),abs(high)) <= 4
    check(pair['interval_within_4ms'] == within and pair['sample_within_4ms'] == (abs(diff)<=4), row)
    return info + [diff, low, high, '通过' if within else '未通过']


def travel_rows(r, v, legs):
    offset = v['state_ns'] - (r['release_ns'] - r['anchor_ns'])
    mask = (offset >= 0) & (offset < 300*MS)
    ns = offset[mask]
    check(len(ns)>=3 and ns[0]<=4*MS and ns[-1]>=296*MS and np.diff(ns).max()<=4*MS, 'travel window')
    for name, sign, hip in [('RL_hip_joint',-1,1), ('RR_hip_joint',1,3)]:
        leg = legs.index(name)
        hits = []
        for side in ['real','sim']:
            q = v[side+'_q'][mask,leg]
            crossed = np.convolve((sign*q>=.2).astype(int), np.ones(3,dtype=int), mode='valid')
            ids = np.flatnonzero(crossed==3)
            at = int(ns[ids[0]]) if len(ids) else None
            check(r['travel_ns'][name][side] == at, name)
            hits.append(at)
        diff = None if None in hits else (hits[1]-hits[0])/MS
        errs = [rms(v['sim_'+k][mask,j]-v['real_'+k][mask,j]) for k,j in
                [('q',leg), ('hip_dq',hip), ('hip_tau',hip)]]
        yield [name, sign*.2, *(None if x is None else x/MS for x in hits), diff,
               '双方均确认' if diff is not None else '窗内未配对', *errs]


def phases(r, v, key, joints, rows):
    legs = [n for n in joints if not n.endswith('_foot_joint')]
    wheels = [n for n in joints if n.endswith('_foot_joint')]
    clock = v['state_ns'] + r['anchor_ns']
    for phase,d in r['phases'].items():
        tags = key + [PHASE[phase]]
        start, stop = d['start_ns'], d['stop_ns']
        i = (v['imu_ns']>=start) & (v['imu_ns']<stop)
        j = (v['state_ns']>=start) & (v['state_ns']<stop)
        check(j.sum()==d['n_state'] and i.sum()==d['n_imu'] and i.any() and j.any(), tags)
        for field, mask, metric in [('q',j,'leg_rad'), ('wheel',j,'wheel_rad_s'), ('gyro',i,'gyro_rad_s'),
                                  *((x,i,x+'_rmse_deg') for x in ['tilt','roll','pitch','yaw'])]:
            equal(rms(v['sim_'+field][mask]-v['real_'+field][mask], axis=0), d[metric])
        tilt = abs(v['sim_tilt'][i]-v['real_tilt'][i])
        equal(tilt.max(), d['tilt_peak_error_deg'])
        check(v['imu_ns'][i][tilt.argmax()]==d['tilt_peak_error_ns'], tags)
        equal(rms(v['gravity_error_deg'][i]), d['gravity_rmse_deg'])
        summary = tags + [d['n_state'], d['n_imu']]
        for names, field, label in [(legs,'leg_rad','腿位 rad'),(wheels,'wheel_rad_s','轮速 rad/s')]:
            x = d[field]
            summary.extend([rms(x),max(x),names[np.argmax(x)]])
            rows['16轴误差'].extend(tags+[n,label,e] for n,e in zip(names,x))
        rows['分段总表'].append(summary + [d['tilt_rmse_deg'],d['tilt_peak_error_deg'],d['gravity_rmse_deg'],
                                    d['roll_rmse_deg'],d['pitch_rmse_deg'],d['yaw_rmse_deg'],*d['gyro_rad_s']])
        if phase in ('rise','sit','release'):
            edge = r['edges'][phase]
            check(edge['confirmation_samples']==3 and sorted(x['joint'] for x in edge['joints'])==sorted(joints),tags)
            for x in edge['joints']:
                info = response(x,clock,start+r['anchor_ns'],stop+r['anchor_ns'])
                rows['16轴响应'].append(tags+[x['joint']]+info)
        if phase == 'release':
            rows['后髋行程'].extend(key+values for values in travel_rows(r,v,legs))
        if phase == 'turn':
            s = r['metrics']['summary']
            check(r['status']=='aborted',tags)
            equal(s['error_deg'],s['sim_end_deg']-s['real_end_deg'])
            for side in ('real','sim'):
                at_zero = np.interp(s['zero_s']*1e9, v['imu_ns'], v[side+'_yaw'])
                equal(s[side+'_delta_after_zero_deg'],s[side+'_end_deg']-at_zero)
                equal(s['tilt_'+side+'_max_deg'],v[side+'_tilt'].max())
            real, sim = s['real_delta_after_zero_deg'],s['sim_delta_after_zero_deg']
            direction = '反向' if real*sim<0 else '同向' if real*sim>0 else '不确定'
            rows['转向制动'].append(key+['已中止',s['real_end_deg'],s['sim_end_deg'],s['error_deg'],real,sim,
                    direction,d['yaw_rmse_deg'],s['tilt_real_max_deg'],s['tilt_sim_max_deg'],','.join(s['screen_failures'])])


def main(root):
    index = read(root/'index.json')
    frozen = read(root/'frozen.json', index['frozen_sha256'])
    check(sha(root/'search.json') == frozen['search_sha256'], 'search')
    check(sha(Path(__file__).with_name('verify.py'))==index['code_sha256'], 'verify.py')
    check(len(index['table'])==9 and len(set(index['joints']))==16, 'cases')
    rows = {k:[] for k in HEADERS}
    curves = 0
    for case, variants in index['table'].items():
        check(set(variants)==set(LABEL),case)
        identity = set()
        for model, h in variants.items():
            path = root/'curves'/f'{case}-{model}.json'
            r = read(path,h)
            check(r['name']==case and r['condition']==model and not r['window']['issues'],path)
            if model!='inertia_half':
                check(r['fingerprint']==frozen['profiles'][model]['fingerprint'],path)
            check(r['step_ns']==(250000 if model=='inertia_half' else 500000),path)
            identity.add((r['anchor_ns'],r['input_sha256'],r['history_sha256'],r['window']['command_sha256']))
            curve = path.with_suffix('.npz')
            check(r['curve']==curve.name and sha(curve)==r['sha256'], curve)
            with np.load(curve, allow_pickle=False) as data:
                v = dict(data)
            check(all((np.diff(v[t])>0).all() for t in ['state_ns','imu_ns']),curve)
            phases(r,v,[case,model,LABEL[model]],index['joints'],rows)
            curves += 1
        check(len(identity)==1,case)
    report = dict(source_sha256=sha(root/'index.json'), code_sha256=sha(Path(__file__)), curves=curves, files={})
    for name, data in rows.items():
        file = root/(name+'.csv')
        header = HEADERS[name]
        check(all(len(row)==len(header) for row in data),file)
        with file.open('w',encoding='utf-8-sig',newline='') as out:
            csv.writer(out).writerows([header,*data])
        with file.open(encoding='utf-8-sig',newline='') as inp:
            check(sum(1 for _ in csv.reader(inp))==len(data)+1, file)
        report['files'][file.name] = dict(rows=len(data),sha256=sha(file))
    (root/'导出索引.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
