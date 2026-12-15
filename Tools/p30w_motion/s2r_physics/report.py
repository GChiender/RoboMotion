"""Produce clock-causal joint evidence and tables, one row per input, axis and phase."""
from pathlib import Path
import json,csv,sys,collections
import p30_pair as p
from score_case import read,aligned,score_all
from p30_pair import np, OUT, ROOT, MS, NS, NAMES
sys.path.insert(0,str(ROOT/'unit_tests/task_p30w_sim_real'))
from study import edges
from joint_response import estimate_response, CONTROL

def onset(d,w,sim,anchor):
    hi=anchor+500*MS
    st=d['state_board_ns']
    tc=d['target_board_ns']
    si=(st>=anchor-100*MS)&(st<=hi)
    ci=(tc>=anchor-100*MS)&(tc<=hi)
    clip=dict(send_ns=st[si],mono_ns=d['state_host_mono_ns'][si],state=d['state'][si],state_fields=d['state_fields'],
              joint_names=d['joint_names'],target_fields=d['target_fields'],raw_target=d['target'][ci],
              raw_target_send_ns=tc[ci],raw_target_mono_ns=d['target_host_mono_ns'][ci])
    changes=[r for r in edges(tc[ci],d['target'][ci],anchor) if r['send_ns']<anchor+250*MS]
    sim_input={k:sim[k] for k in ('q','dq','t_ns')}
    sim_input['joint_names']=np.array(NAMES)
    output=estimate_response(clip,dict(changes=changes,partial_after=True),sim_input)
    rows={r['joint']:r for r in output['joints']}
    for name in NAMES:
        if name not in rows:
            rows[name]=dict(joint=name,command_ns=None,real={'status':'no_quiet_edge'},sim={'status':'no_quiet_edge'})
    return rows

def save_csv(path,records):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main(right_only=False):
    base=OUT/'v1'
    fixed=read(base/'frozen.json')
    if right_only:base=base/'right_only'
    result=base/'reports'
    result.mkdir()
    d=p.load(); overview=[]; joint=[]; delays=[]; imu=[]; logs=[]
    for fold in ('fit','holdout'):
        rows=score_all(base/fold)
        selected=['factory','ref_mu0.70_drag1.00_lag0',fixed['best_ref']]
        for row in rows:
            name=row['name']
            for period,mt in row['metrics'].items():
                x=dict(group=fold,profile=name,period=period,failed=row['rank'][0],
                   loss=row['rank'][1],t_yaw_error_1s=row['yaw_error_exceeds_1_s'],
                   t_tilt_error_5s=row['tilt_error_exceeds_5_s'],t_tilt_45s=row['tilt_above_45_s'])
                overview.append(dict(x,**{k:v for k,v in mt.items() if k!='by_axis'}))
                if name not in selected:continue
                for j,axis in enumerate(NAMES):
                    joint.append(dict(group=fold,profile=name,period=period,axis=axis,
                        q_rmse_rad=mt['by_axis']['q'][j] if not p.WHEEL[j] else None,
                        dq_rmse_rad_s=mt['by_axis']['dq'][j],tau_report_vs_model_nm=mt['by_axis']['tau'][j]))
                imu.append(dict(group=fold,profile=name,period=period,yaw_rmse_deg=mt['yaw_deg'],
                    tilt_rmse_deg=mt['tilt_deg'],max_tilt_deg=mt['max_tilt_deg'],max_real_tilt_deg=mt['max_real_tilt_deg'],
                    **{k+'_'+axis:mt['by_axis'][k][idx] for k in ('acc','gyro') for idx,axis in enumerate('xyz')}))
            if name not in selected:continue
            w=p.cut(d,row['group'],right_only=right_only)
            with np.load(base/fold/name/'trajectory.npz') as ref:
                sim=dict(ref)
            a=aligned(w,sim)
            np.savez_compressed(result/(fold+'_'+name+'.npz'),**a,gates=w['gates'],names=np.array(NAMES))
            for direction,(start,end) in zip(('CW',) if right_only else ('CCW','CW'),w['gates']):
                raw=onset(d,w,sim,start)
                for j,axis in enumerate(NAMES):
                    item=raw[axis]
                    reason=''
                    v=dict(group=fold,profile=name,direction=direction,axis=axis,command_ns=item['command_ns'])
                    for source in ('real','sim'):
                        r=item[source]; ok=r.get('delay_ms') is not None
                        status=r['status']
                        if source=='sim' and row['tilt_above_45_s'] is not None and start>=w['gates'][0,0]+row['tilt_above_45_s']*NS:
                            status='already_fallen'
                            ok=False
                        if p.WHEEL[j] and r.get('channel')=='q':
                            status='wheel_position_unusable'
                            ok=False
                        v[source+'_status']=status
                        v[source+'_delay_ms']=r['delay_ms'] if ok else None
                        v[source+'_interval_ms']=json.dumps(r['interval_ms']) if ok else ''
                        v[source+'_signal']=r.get('channel') if ok else None
                    match=(v['sim_delay_ms'] is not None and v['real_delay_ms'] is not None and v['sim_signal']==v['real_signal'])
                    v['same_axis_signal_delta_ms']=v['sim_delay_ms']-v['real_delay_ms'] if match else None
                    delays.append(v)
                    logs.append(dict(interpreted=v,original=item))
    save_csv(result/'summary.csv',overview)
    save_csv(result/'axes.csv',joint)
    save_csv(result/'imu.csv',imu)
    save_csv(result/'delays.csv',delays)
    with (result/'edges.json').open('x') as f:json.dump(logs,f,indent=2,allow_nan=False)
    for k in ['real_status','sim_status']:
        print(k,collections.Counter(x[k] for x in delays))
    for r in delays:
        if r['group']=='holdout' and r['profile']==fixed['best_ref'] and r['real_delay_ms'] is not None:
            print(r)

if __name__=='__main__':main()
