"""Check and export the numerical study without any model fitting."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,header,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(header)
        for row in rows:
            if len(row)!=len(header):
                raise ValueError(name)
            out.writerow(row)
def verify(ok):
    if not ok:
        raise ValueError("missing or inconsistent evidence")


stage=root/'约束灵敏度'
lag=root/'髋轴响应'
manifest=read(root/'study.json')
verify(read(root/'index.json')['study_sha256']==sha(root/'study.json'))
verify(read(stage/'index.json')['source']==sha(root/'index.json'))
verify(read(lag/'index.json')['source']==sha(stage/'index.json'))
legs=[leg+'_'+joint+'_joint' for leg in ['FL','RL','FR','RR'] for joint in ('hip','thigh','calf')]
wheels=[leg+'_foot_joint' for leg in ['FL','RL','FR','RR']]
data={}
files={}
srows,jrows,erows,trows,forces=[],[],[],[],[]
stage_name=dict(rise='起身',hold='站姿保持',sit='坐下',release='卸力 0–300 ms',late='卸力 300–1200 ms',
                turn='中止转向',rise6='起身前 6 秒')
labels=dict(factory='原厂',support='支撑',viscous='小腿加黏性阻尼',dry='小腿干摩擦默认约束',
            imp='小腿仅改 solimp',ref='小腿仅改 solref',firm='仅小腿',thigh='仅大腿',both='大小腿',
            support_half='支撑半步长',firm_half='仅小腿半步长',both_half='大小腿半步长',
            support_lag='支撑加髋延迟',both_lag='大小腿加髋延迟',both_lag3='大小腿加髋延迟 3 ms',
            both_half_lag='大小腿加髋延迟半步长',support_check='支撑重复',both_check='大小腿重复')
status=dict(estimated='确认越阈',preexisting_motion='已有运动',ambiguous_command='连续指令',
            no_eligible_edge_at_boundary='无合格独立驱动边沿',truncated='窗内未确认',opposite_motion='先反向',
            phase_boundary='确认跨段',no_effective_change='无有效力矩变化')
for folder in (root,stage,lag):
    for case,profile_map in read(folder/'index.json')['table'].items():
        for p,h in profile_map.items():
            path=folder/f'{case}-{p}.json'
            verify(sha(path)==h)
            r=read(path)
            curve=folder/r['curve']
            verify(r['name']==case and r['condition']==p and sha(curve)==r['sha256'])
            verify(p not in data.setdefault(case,{}))
            data[case][p]=r
            files[case,p]=curve
            with np.load(curve,allow_pickle=False) as f:
                v=dict(f)
            for phase,d in r['phases'].items():
                keys=[case,p,labels[p],stage_name[phase]]
                start,stop=d['start_ns'],d['stop_ns']
                j=(v['state_ns']>=start)&(v['state_ns']<stop)
                i=(v['imu_ns']>=start)&(v['imu_ns']<stop)
                verify(j.sum()==d['n_state'] and i.sum()==d['n_imu'])
                for signal,mask,key in [('q',j,'leg_rad'),('wheel',j,'wheel_rad_s'),('gyro',i,'gyro_rad_s'),
                                        ('tilt',i,'tilt_rmse_deg'),('yaw',i,'yaw_rmse_deg')]:
                    err=(v['sim_'+signal]-v['real_'+signal])[mask]
                    np.testing.assert_allclose(np.sqrt(np.mean(err**2,axis=0)),d[key],rtol=1e-10,atol=1e-12)
                for kind,names,field in [('腿位 rad',legs,'leg_rad'),('轮速 rad/s',wheels,'wheel_rad_s')]:
                    for name,error in zip(names,d[field]):
                        jrows.append(keys+[name,kind,error])
                srows.append(keys+[d['n_state'],d['n_imu'],np.mean(np.square(d['leg_rad']))**.5,
                       max(d['leg_rad']),legs[int(np.argmax(d['leg_rad']))],d['leg_rad'][8],
                       max(d['wheel_rad_s']),d['tilt_rmse_deg'],d['tilt_peak_error_deg'],
                       d['gravity_rmse_deg'],*d['gyro_rad_s']])
                if phase in r.get('edges',{}):
                    rows=r['edges'][phase]['joints']
                    verify(sorted(x['joint'] for x in rows)==sorted(legs+wheels))
                    for joint in rows:
                        pair=joint['pair']
                        info=[]
                        for label in ['real','sim']:
                            x=joint[label]
                            info.extend([status[x['status']],x.get('channel'),x.get('delay_ms'),
                                         *(x.get('interval_ms') or [None,None])])
                            if x['status']=='estimated':
                                verify(start<=x['confirmation_ns']-r['anchor_ns']<stop)
                        erows.append(keys+[joint['joint'],*info]+([pair['real_minus_sim_ms'],
                                     *pair['bracket_ms'],'通过' if pair['interval_within_4ms'] else '未通过']
                                     if pair else [None,None,None,'未验证']))
            if 'release_ns' in r:
                t=v['trace_ns']/1e6
                common=(t>=0)&(t<300)
                def first(signal):
                    ids=np.flatnonzero((v[signal]>0)&common)
                    return None if not len(ids) else t[ids[0]]
                forces.append([case,p,labels[p],first('trace_wheel_N'),first('trace_thigh_N'),
                              v['trace_wheel_height_mm'][common].min(),v['trace_q'][common][-1],
                              v['trace_dq'][common][-1],max(abs(v['trace_dry_nm'][common])),
                              r['max_abs_moment_residual_nm']])
            if 'status' in r:
                s=r['metrics']['summary']
                verify(r['status']=='aborted')
                trows.append([case,p,labels[p],s['real_end_deg'],s['sim_end_deg'],s['error_deg'],
                            s['real_delta_after_zero_deg'],s['sim_delta_after_zero_deg'],s['yaw_rmse_deg'],
                            s['tilt_real_max_deg'],s['tilt_sim_max_deg'],','.join(s['screen_failures'])])
for case,cases in data.items():
    verify(len({r['window']['command_sha256'] for r in cases.values()})==1)
    verify(len({r['input_sha256'] for r in cases.values()})==1)
    verify(len({r['anchor_ns'] for r in cases.values()})==1)
keys=['窗口','模型代码','条件','阶段']
table('分段总表.csv',keys+['状态帧','IMU帧','综合腿位RMSE rad','最差腿位RMSE rad','最差腿轴',
      '右前小腿RMSE rad','最差轮速RMSE rad/s','倾角RMSE度','倾角峰差度','重力方向RMSE度',
      '陀螺X RMSE rad/s','陀螺Y RMSE rad/s','陀螺Z RMSE rad/s'],srows)
table('16轴误差.csv',keys+['关节','指标','RMSE'],jrows)
table('16轴响应.csv',keys+['关节']+[prefix+field for prefix in ['实机','仿真']
        for field in ['状态','通道','越阈ms','下界ms','上界ms']]+
        ['实机减仿真ms','差值下界ms','差值上界ms','仅采样差区间4ms初筛'],erows)
table('右前接触诊断.csv',keys[:3]+['右前轮首次法向力为正ms','右前大腿首次法向力为正ms','右前轮最小离地mm',
      '300ms前最后小腿位置rad','300ms前最后小腿速度rad/s','最大小腿干摩擦绝对值Nm','力矩平衡最大残差Nm'],forces)
table('转向与回零.csv',keys[:3]+['实机末角度','仿真末角度','仿真减实机度','实机回零后变化度',
      '仿真回零后变化度','航向RMSE度','实机倾角峰值度','仿真倾角峰值度','筛除原因'],trows)
print('trajectories, stages, joints, responses, contacts, turns',len(files),len(srows),len(jrows),len(erows),len(forces),len(trows))

# Use only the three full cycles for equal-weight development comparisons.
phases={}
for phase in ['rise','hold','sit','release','late','rise6']:
    section=phases[phase]={}
    for profile in data['A1']:
        runs=[data[case][profile]['phases'][phase] for case in ('A1','A2','A3','C')
              if profile in data[case] and phase in data[case][profile]['phases']]
        if not runs:
            continue
        loc=np.array([x['leg_rad'] for x in runs])
        section[profile]=dict(n=len(runs),leg_rmse=float(np.mean(loc**2)**.5),
                max_leg_rmse=float(loc.max()),worst_leg=legs[loc.max(axis=0).argmax()],
                max_by_leg=loc.max(axis=0).tolist(),fr_calf_rmse=loc[:,8].tolist(),
                max_wheel_rmse=max(max(x['wheel_rad_s']) for x in runs),
                tilt_rmse=float(np.mean([x['tilt_rmse_deg'] for x in runs])),
                max_gyro_rmse=max(max(x['gyro_rad_s']) for x in runs))
checks={}
for p in ('support','support_lag','both','both_lag3','both_lag','both_half_lag'):
    check=[]
    for case in ('A1','A2','A3'):
        for j in data[case][p]['edges']['release']['joints']:
            if j['joint'].endswith('_hip_joint'):
                check.append(j)
    verify(len(check)==12)
    checks[p]=dict(identified=sum(j['pair'] is not None for j in check),
                   bracket_4ms=sum(j['pair'] is not None and j['pair']['interval_within_4ms'] for j in check))
report=dict(code_sha256=sha(Path(__file__)),phases=phases,hips=checks,leg_order=legs,
            trajectories=len(files),phase_count=len(srows),edges=len(erows),
            stage_index={str(p.relative_to(root)):sha(p/'index.json') for p in (root,stage,lag)})
(root/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

# Preserve the counterexample: threshold onset can match while the rest of the trajectory is too fast.
hip_rows=[]
for case in ['A1','A2','A3']:
    for p in ('support','both','both_lag','both_half_lag'):
        row=data[case][p]
        with np.load(files[case,p]) as v:
            t=(v['state_ns']-(row['release_ns']-row['anchor_ns']))/1e6
            times=[]
            for side in ['real','sim']:
                q=v[side+'_q'][:,legs.index('RL_hip_joint')]
                hits=np.flatnonzero((t>=0)&(t<300)&(q<=-.2))
                if not len(hits):
                    raise ValueError("missing reference crossing")
                times.append(t[hits[0]])
            hip_rows.append([case,p,*times,times[0]-times[1]])
table('左后髋行程复核.csv',['组别','条件','实机到达负0.2rad毫秒','仿真到达负0.2rad毫秒',
                       '仿真提前毫秒'],hip_rows)

r=data['A3']['both_lag']
profile=dict(purpose='Offline A-session development only. Not approved for transfer or physical actuation.',
             condition='both_lag',mujoco=manifest['mujoco'],urdf=manifest['urdf'],
             nominal_step_ns=500000,urdf_sha256=sha(Path(manifest['urdf'])),
             support=manifest['frozen_support'],gravity_scale=read(stage/'index.json')['levels'],
             friction=dict(axes=[n for n in legs if not n.endswith('_hip_joint')],
                           solimp=[.999,.999,.001,.5,2],solref=[.002,1]),
             effective_parameters=r['parameters'],plant_fingerprint=r['fingerprint'],
             reproduction='sensitivity.variant(factory, support, "both", gravity_scale) + dynamics.simulate(parameters=effective_parameters)',
             clearly_failed=['FL calf response','RL hip trajectory','turn and braking'],
             not_validated=['independent sessions','external pose','rise and sit onset','high speed'])
(root/'离线候选.json').write_text(json.dumps(profile,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
