"""Run the four frozen development turns and keep failure cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from turn_cases import (load_case, rolling, plant, compare, predict, score_mit, require,
                        CASES, PHASES, HERE, SOURCE, OUT, ARCHIVE, sha, read, MS, dyn)
from policy_input import Actor, HASHES, DEFAULT, ort
from experiment import enrich, phase_metrics, write
from auto_action_turn import settling_limits, STILL_RATE

INTERVAL=500*MS
TYPES={'one':'实测反馈单步','raw':'行走段直接用仲裁值','copy':'复制首帧','recurrent':'实测反馈动作递推','sim':'仿真反馈闭环'}
LABELS=dict(zip(PHASES,['起转前','仲裁至切换','切换后100ms','持续转向','回零后200ms','回零后200ms至末尾','全窗']))


def scrub(c):
    # Whitelist only initial conditions, timing and the generated SE2 schedule.
    masked={k:c[k] for k in ('ticks','mode','yaw','order','warm','t0','end','state_time','imu_time',
                              'initial','pre_t','pre_u')}
    for key in ('q','dq','omega','gravity','prior','actual'):
        masked[key]=c[key].copy()
        masked[key][c['warm']:]=np.nan
    return masked


def first_motion(t,rate,at,sign,bias):
    """First directional three-sample crossing. Missing baseline is unverified."""
    k=t.searchsorted(at)
    if k==0 or k+2>=len(t) or abs(rate[k-1]-bias)>STILL_RATE:
        return None
    moving=(rate-bias)*sign>STILL_RATE
    for j in range(k,len(t)-2):
        if t[j]-at>1000*MS:
            break
        if not moving[j-1] and moving[j:j+3].all():
            return [(int(t[j-1])-at)/MS,(int(t[j])-at)/MS]
    return None


def brake(t,yaw,gyro,zero,bias):
    """First qualifying forward 500 ms, plus the independently fixed final 500 ms."""
    require(len(t)>1 and np.all(np.diff(t)>0) and np.diff(t).max()<=10*MS
            and t[0]<=zero<=t[-1]-INTERVAL and np.isfinite([yaw,gyro]).all(),'invalid braking window')
    span,speed=settling_limits(1.)
    rate=gyro-bias
    first=int(t.searchsorted(zero))
    direction=np.sign(np.interp(zero,t,yaw))
    y0=float(np.interp(zero,t,yaw))
    peak=first+int(np.argmax(direction*yaw[first:]))
    tail=int(t[-1])-INTERVAL
    i=t.searchsorted(tail)
    angles=np.r_[np.interp(tail,t,yaw),yaw[i:]]
    rates=np.r_[np.interp(tail,t,rate),rate[i:]]
    mid=float(np.median(yaw[i:]))
    row=dict(zero_deg=y0,tail_deg=mid,tail_minus_zero_deg=mid-y0,
             peak_deg=float(yaw[peak]),peak_after_zero_ms=(int(t[peak])-zero)/MS,
             peak_to_tail_deg=mid-float(yaw[peak]),first_quiet_ms=None,confirmation_ms=None,
             tail_still=bool(np.ptp(angles)<=span and abs(rates).max()<=speed),
             tail_range_deg=float(np.ptp(angles)),tail_peak_rate=float(abs(rates).max()))
    for j in range(first,i+1):
        if t[j]>tail:
            break
        k=t.searchsorted(t[j]+INTERVAL)
        if (np.ptp(yaw[j:k+1])<=span and abs(rate[j:k+1]).max()<=speed):
            row.update(first_quiet_ms=(int(t[j])-zero)/MS,confirmation_ms=(int(t[k])-zero)/MS)
            break
    return row


def trace_metrics(c,v):
    start,zero=[c['bounds'][k]-c['anchor'] for k in (0,3)]
    t=v['imu_ns']
    real_bias=c['meta']['tail']['gyro_bias_rad_s']
    direction=np.sign(c['aux']['yaw'])
    result={}
    for tag,bias in [('real',real_bias),('sim',0.)]:
        y=v[tag+'_yaw']
        rate=v[tag+'_gyro_z']
        row=brake(t,y,rate,zero,bias)
        row['motion_after_se2_ms']=first_motion(t,rate,start,direction,bias)
        row['cruise_deg_s']=float((np.interp(zero-500*MS,t,y)-np.interp(start+500*MS,t,y))
                                  /((zero-start)*1.e-9-1))
        result[tag]=row
    result['brake_delta_error_deg']=result['sim']['tail_minus_zero_deg']-result['real']['tail_minus_zero_deg']
    result['error_before_zero_deg']=result['sim']['zero_deg']-result['real']['zero_deg']
    return result


def evaluate(job):
    name,folder=job
    card,bot=plant()
    c=load_case(name)
    ref=c['reference']
    require(ref['fingerprint']==dyn.model_fingerprint(bot) and c['meta']['urdf_sha256']==card['urdf_sha256'],
            'plant drift')
    file=ARCHIVE/'curves'/ref['curve']
    require(sha(file)==ref['sha256'],'archived open-loop trace drift')
    with np.load(file,allow_pickle=False) as f:
        opened=dict(f)
    # Discard real measurements and targets after the initial condition for the whole run.
    cmds,sim=rolling(scrub(c),card,bot,c['end'])
    normal,repeated=rolling(c,card,bot,c['end'])
    for x,y in [(cmds,normal)]+[(sim[key],repeated[key]) for key in sim]:
        np.testing.assert_array_equal(x,y)
    score,v=compare(c['meta'],c['anchor'],c['real'],sim)
    enrich(v,c['anchor'],c['real'],sim)
    v={k:x for k,x in v.items() if '_geometry_' not in k}
    for k in ('state_ns','imu_ns','real_yaw','real_tilt','real_q','real_wheel','real_gyro'):
        np.testing.assert_array_equal(v[k],opened[k])
    for k in ('yaw','tilt','gyro_z','q','wheel'):
        v['open_'+k]=opened['sim_'+k]
    v['zero_ns']=np.int64(c['bounds'][3]-c['anchor'])
    warm=c['warm']
    stop=warm+len(cmds)
    sl=slice(warm,stop)
    predictions={k:predict(c,k)[:len(cmds)] for k in TYPES if k!='sim'}
    predictions['sim']=cmds
    scores={k:score_mit(c,x) for k,x in predictions.items()}
    labels=Actor().names
    v.update(tick_ns=c['ticks'][sl]-c['anchor'],mode=c['mode'][sl],yaw_input=c['yaw'][sl],
             state_age_ns=c['ticks'][sl]-c['state_time'][sl],imu_age_ns=c['ticks'][sl]-c['imu_time'][sl],
             command_names=np.array(labels),real_mit=c['actual'][sl],phase=c['phase'][sl])
    for k,x in predictions.items():
        v[k+'_mit']=x
    closed=trace_metrics(c,v)
    require(closed['real']['tail_still'] and abs(closed['real']['tail_deg']-c['meta']['tail']['measured_yaw_deg'])<1.e-4,
            'real tail mismatch')
    issues=list(score['summary']['screen_failures'])
    if not closed['sim']['tail_still']:
        issues.append('tail_not_still')
    edges=[0]+[stamp-c['anchor'] for stamp in c['bounds']]+[c['end']-c['anchor']+1]
    phases={k:phase_metrics(v,start,end) for k,start,end in zip(PHASES,edges,edges[1:])}
    record=dict(case=name,trial_status=c['meta']['trial']['execution_status'],scope='development_only',
                independent=False,physical_transfer=False,metrics=score,phases=phases,braking=closed,
                commands=scores,command_names=list(labels),first_board_ns=c['t0'],end_board_ns=c['end'],
                anchor_ns=c['anchor'],input_sha256=c['meta']['native_sha256'],sdk_se2_sha256=c['aux']['npz_sha256'],
                fingerprint=ref['fingerprint'],changed_ticks=int(len(c['ticks'])),warm=warm,scored_ticks=len(cmds),
                discarded_after_tail=int(len(c['ticks'])-stop),verified_scrub=True,issues=issues,
                se2_start_to_walk_ms=(c['switch']-c['bounds'][0])/MS,
                se2_zero_to_stand_ms=(c['stand']-c['bounds'][3])/MS,
                open_loop=ref['metrics']['summary'],open_sha256=ref['sha256'])
    npz=folder/(name+'.npz')
    np.savez_compressed(npz,**v)
    record['npz_sha256']=sha(npz)
    write(folder/(name+'.json'),record)
    return record


def table(folder,name,header,lines):
    with (folder/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(lines)


def tables(folder,records):
    whole=[]
    stages=[]
    actions=[]
    feedback=[]
    for r in records:
        case=r['case']
        m=r['metrics']['summary']
        o=r['open_loop']
        b=r['braking']
        real,sim=b['real'],b['sim']
        whole.append([case,r['trial_status'],m['real_end_deg'],o['sim_end_deg'],m['sim_end_deg'],
                      o['error_deg'],m['error_deg'],o['yaw_rmse_deg'],m['yaw_rmse_deg'],
                      o['tilt_sim_max_deg'],m['tilt_sim_max_deg'],m['tilt_error_max_deg'],
                      b['error_before_zero_deg'],b['brake_delta_error_deg'],','.join(r['issues'])])
        edges=[x['motion_after_se2_ms'] or [None,None] for x in (real,sim)]
        stages.append([case,r['se2_start_to_walk_ms'],r['se2_zero_to_stand_ms'],*edges[0],*edges[1],
                       *[x[k] for k in ('cruise_deg_s','tail_minus_zero_deg','peak_to_tail_deg',
                           'first_quiet_ms','confirmation_ms','tail_still') for x in (real,sim)]])
        for kind,phases in r['commands'].items():
            for label,x in phases.items():
                for j,value in enumerate(x['axis_rmse']):
                    actions.append([case,TYPES[kind],LABELS[label],r['command_names'][j],
                                    'rad' if j<12 else 'rad/s',x['n'],value])
        for label,x in r['phases'].items():
            for wheel,field,unit in [(False,'leg_rad','rad'),(True,'wheel_rad_s','rad/s')]:
                joints=[n for n in dyn.JOINTS if n.endswith('_foot_joint')==wheel]
                for joint,value in zip(joints,x[field],strict=True):
                    feedback.append([case,LABELS[label],joint,unit,x['n_state'],value])
            for key,value in zip(['wx','wy','wz'],x['gyro_rad_s'],strict=True):
                feedback.append([case,LABELS[label],key,'rad/s',x['n_imu'],value])
            for key in ('tilt','roll','pitch','yaw'):
                feedback.append([case,LABELS[label],key,'deg',x['n_imu'],x[key+'_rmse_deg']])
    table(folder,'转向误差','试次 实机状态 实机末角_deg 同MIT开环末角_deg 同SE2闭环末角_deg 开环末角差_deg 闭环末角差_deg 开环航向RMSE_deg 闭环航向RMSE_deg 开环峰值倾角_deg 闭环峰值倾角_deg 闭环倾角最大偏差_deg 回零时角差_deg 回零后新增角差_deg 未通过项',whole)
    table(folder,'切换与制动','试次 仲裁至行走_ms 回零至站姿_ms 实机起转下界_ms 实机起转上界_ms 仿真起转下界_ms 仿真起转上界_ms 实机中段_deg_s 仿真中段_deg_s 实机回零变化_deg 仿真回零变化_deg 实机峰后变化_deg 仿真峰后变化_deg 实机静止起点_ms 仿真静止起点_ms 实机确认_ms 仿真确认_ms 实机末窗静止 仿真末窗静止',stages)
    table(folder,'指令逐轴','试次 模式 阶段 指令轴 单位 帧数 RMSE',actions)
    table(folder,'闭环反馈','试次 阶段 通道 单位 帧数 RMSE',feedback)


def contract():
    card,_=plant()
    sources=[HERE/n for n in ('turn_summary.py','turn_driver.py','turn_cases.py')]
    sources+=[HERE.parent/'interactive/policy_input.py',HERE.parent/'study.py',
              HERE.parent/'intake/replay_group.py',OUT/'仲裁核验/audit.json']
    return dict(model=card,policy={k:sha(DEFAULT/k) for k in HASHES},ort=ort.__version__,
                source={p.name:sha(p) for p in sources},cases=CASES,scope='development_only')


def main(folder):
    folder.mkdir(parents=True,exist_ok=False)
    card=contract()
    require(card['policy']==HASHES,'policy hash mismatch')
    write(folder/'contract.json',card)
    with ProcessPoolExecutor(4) as pool:
        records=list(pool.map(evaluate,[(n,folder) for n in CASES]))
    require(card==contract(),'source changed during evaluation')
    tables(folder,records)
    write(folder/'index.json',dict(independent=False,physical_transfer=False,
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    for row in records:
        print(row['case'],row['scored_ticks'],row['metrics']['summary']['error_deg'],row['issues'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
