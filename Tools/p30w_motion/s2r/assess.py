"""Re-evaluate saved trajectories. Requires no simulator and never writes to the robot."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
from . import history,transform,settled20,yaw,tilt_error,DT
from .identify import write,SHA

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def table(folder,name,header,rows):
    with (folder/name).open('x',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f)
        out.writerow(header)
        out.writerows(rows)

def check_policy(root):
    run=root/'运动策略'
    model_path=root/'转向模型/model_v2.json'
    policy=read(run/'policy.json')
    assert digest(model_path)==policy['model_sha256']
    data=np.load(run/'holdout_rollouts.npz',allow_pickle=False)
    model=read(model_path)
    result={}
    for i,k in enumerate(['baseline','params']):
        stats=[]
        np.testing.assert_array_equal(data['theta'][i],policy[k])
        for j,(goal,gain,lag,_,_) in enumerate(data['cases'].T):
            seq=np.repeat(data['cmd'][:,i,j],5)
            cmd=np.pad(transform(seq,model['anchors']),(int(lag),0))[:len(seq)]
            omega=gain*history(cmd)@np.r_[model['positive'],model['negative']]
            e=goal-np.cumsum(omega)*DT
            np.testing.assert_allclose(data['error'][:,i,j],e[4::5],atol=1.e-10)
            np.testing.assert_allclose(data['rate'][:,i,j],omega[4::5],atol=1.e-10)
            stats.append((settled20(e,omega),abs(np.degrees(e[-1]))))
        ok,err=zip(*stats)
        result[k]=dict(count=len(ok),passed=sum(ok),mean_abs=float(np.mean(err)),p95=float(np.percentile(err,95)))
    return result

def check_vision(root,save):
    single=root/'视觉运动闭环/统一复核'
    for channel in ['video0','video2']:
        for angle in (30,60,90,120,150):
            for sign in (1,-1):
                ids=[read(single/f'{channel}_{kind}_{sign*angle:+d}.json')['trace'][1]['observation']['frame_id']
                     for kind in ['baseline','params']]
                assert ids[0] and ids[0]==ids[1]
    folder=root/'双摄惯导闭环/同步复核'
    pairs=read(folder/'pairs.json')
    index={(p['video2'],p['video0']):p['dt_ns'] for p in pairs}
    assert len(index)==len(pairs)==199 and max(map(abs,index.values()))<=10_000_000
    checks=[];errors=[]
    for label,metrics in read(folder/'metrics.json').items():
        for row in metrics['rows']:
            stem=f"{label}_{row['goal_deg']:+d}"
            v=np.load(folder/(stem+'.npz'))['trajectory']
            sample=read(folder/(stem+'.json'))
            assert len(v)==250 and row==sample['summary']
            log=sample['trace']
            for frame in log:
                x,y=frame['observations']
                if x.get('valid') and y.get('valid'):
                    assert index[x['sequence'],y['sequence']]==x['observed_board_ns']-y['observed_board_ns']
                else:
                    assert frame['cmd']==0
            if label=='loss':
                assert all(r['cmd']==0 and r['observations'][0]['reason']=='masked' for r in log[9:16])
            # Independent last-half reconstruction relative to the recorded terminal error.
            angle=yaw(v[:,[4,5,6,3]])
            e=np.radians(row['final_error_deg'])+angle[-1]-angle
            np.testing.assert_allclose(np.degrees(e[4::5]),[r['true_error_after_deg'] for r in log],atol=1.e-8)
            passed=row['stable'] and settled20(e,v[:,9]) and all(r['confident'] for r in log[-5:])
            assert passed==row['passed']
            checks.append([label,*[row[k] for k in ['initial_deg','goal_deg','final_error_deg','max_error_last_half_deg','max_rate_last_half','max_tilt_deg','max_drift_m','passed']]])
            if label!='loss':errors.append(row['final_error_deg'])
    table(save,'双摄转向逐次结果.csv',['组别','初始角°','请求角°','终点目标减实测°','末半秒最大偏差°','末半秒最大角速rad/s','最大倾角°','仿真最大偏移m','通过'],checks)
    return dict(count=len(errors),passed=sum(r[-1] for r in checks if r[0]!='loss'),mae=float(np.mean(np.abs(errors))),
                worst=float(np.max(np.abs(errors))),within_one_deg=int(sum(abs(x)<=1 for x in errors)),
                pairs=len(index),max_pair_ms=max(map(abs,index.values()))/1e6,masked_zero=7)

def wave(y):
    bins=np.fft.rfftfreq(8192,d=DT)
    freq=(bins>=1)&(bins<=6)
    spectrum=abs(np.fft.rfft((y-y.mean())*np.hanning(len(y)),8192))
    return float(bins[freq][spectrum[freq].argmax()])

def check_axes(root,raw,save):
    body=root/'原厂策略闭环'
    names=raw['joint_names']
    records=[];signals=[];tilts=[]
    for tag in ('0.00','0.20'):
        base=body/('second_1.300_'+tag)
        row=read(Path(str(base)+'.json'))
        z=np.load(str(base)+'.npz')
        assert row['joint_order']==list(names)
        t=z['board']
        i=raw['state_board_ns'].searchsorted(t,side='right')-1
        a=raw['imu_board_ns'].searchsorted(t,side='right')-1
        assert np.all(i>=0) and np.all(a>=0) and np.max(t-raw['state_board_ns'][i])<4e6
        assert np.max(t-raw['imu_board_ns'][a])<10e6
        sim=z['sim'];real=raw['state'][i]
        tilt=tilt_error(sim[:,[4,5,6,3]],raw['imu'][a,6:10])
        tilts.append(dict(half_s=float(tag),rmse=float(np.mean(tilt**2)**.5),peak=float(tilt.max())))
        rms=[]
        for j,name in enumerate(names):
            wheel=name.endswith('_foot_joint')
            x=real[:,j,int(wheel)]
            y=sim[:,(26 if wheel else 10)+list(z['axis_names']).index(name)]
            rms.append(float(np.mean((x-y)**2)**.5))
            if wheel and tag=='0.20':
                for b,c in raw['turn_command_board_ns'][2:]:
                    k=(t>b+1_000_000_000)&(t<c-1_000_000_000)
                    signals.append([name,'左' if b==raw['turn_command_board_ns'][2,0] else '右',len(x[k]),x[k].mean(),y[k].mean(),wave(x[k]),wave(y[k]),np.corrcoef(x[k],y[k])[0,1]])
        np.testing.assert_allclose(rms,row['per_axis_rmse_rad_or_rad_s'],atol=1e-10)
        records.append(rms)
    records.append(read(body/'接触参数/second.json')[-1]['per_axis_rmse_rad_or_rad_s'])
    edges={}
    for sub in ['reports','right_only/reports']:
        with (root/'物理回放/v1'/sub/'delays.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['group']=='holdout' and r['profile']=='ref_mu0.50_drag0.00_lag5' and r['same_axis_signal_delta_ms']:
                    edges[r['axis']]=[r['direction'],r['real_delay_ms'],r['sim_delay_ms'],r['same_axis_signal_delta_ms']]
    assert len(edges)==3
    rows=[]
    for name,x,y,z in zip(names,*records):
        wheel=name.endswith('_foot_joint')
        limit=.15 if wheel else .02
        rows.append([name,'轮速 rad/s' if wheel else '位置 rad',x,y,z,limit,'通过' if y<=limit else '未通过',*edges.get(name,['未验证','','',''])])
    table(save,'16轴实机对照.csv',['轴名','原厂策略闭环指标','直入RMSE','平滑RMSE','接触候选RMSE','筛查上限','平滑结果','独立MIT回放边沿方向','MIT实测ms','MIT仿真候选ms','仿真减实测ms'],rows)
    table(save,'轮速周期对照.csv',['轴名','转向','稳段采样数','实测均速rad/s','仿真均速rad/s','实测主频Hz','仿真主频Hz','同步相关系数'],signals)
    return dict(tilt_error_deg=tilts,axes_ok=sum(r[6]=='通过' for r in rows),edge_count=len(edges))

def run(root,path,save):
    assert digest(path)==SHA
    save.mkdir(exist_ok=False,parents=True)
    with np.load(path) as raw:axes=check_axes(root,raw,save)
    data=dict(holdout20=check_policy(root),vision=check_vision(root,save),body=axes)
    z=np.load(root/'转向模型/second_v2.npz')
    r=z['estimate_rate']
    candidates=[z['simulated'],np.r_[0,np.cumsum((r[1:]+r[:-1])*.5)*DT],np.r_[0,np.cumsum(r[:-1])*DT]]
    data['integration_rmse_deg']={k:float(np.mean(np.degrees(v-z['observed'])**2)**.5) for k,v in zip(['inclusive','trapezoid','left'],candidates)}
    write(save/'复算结果.json',data)
    print(json.dumps(data,ensure_ascii=False,indent=2))

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
