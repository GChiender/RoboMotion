"""SR13. Vary the starting state only, using the original 16-axis recorded MIT."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np

import native_refine as n
from native_refine import dyn, MS, LATENCY, tc, require, write
from dynamics_score import quaternion_at
from replay_right_ground import euler

STEP=125000
LEADS=(None,1000,500,200)
OUT=n.DEST.parent/'起算时刻'


def preceding(t,at):
    require(t.dtype==np.int64 and t.ndim==1 and len(t)>0 and np.all(np.diff(t)>0)
            and t[0]<=at,'noncausal history')
    return int(t.searchsorted(at,'right'))-1


def causal(w,at):
    i=preceding(w['send_ns'],at)
    require(w['send_ns'][i]==at,'missing exact state')
    row=dict(state=i)
    for kind in ('imu','target'):
        prefix='raw_'+kind+'_'
        j=preceding(w[prefix+'send_ns'],at)
        require(w[prefix+'order'][j]<w['state_order'][i] and
                w[prefix+'mono_ns'][j]<=w['mono_ns'][i],'unavailable prior receipt')
        row[kind]=j
    return row


class Phase:
    """Worker-local linear grid. The first partial step rejoins the frozen lattice."""
    def __init__(self,origin,start,end):
        self.origin=origin
        self.target=(start,end,STEP)
        self.hits=0

    def __getattr__(self,key):
        return getattr(np,key)

    def arange(self,*args,**kw):
        if args==self.target and kw.get('dtype')==np.int64:
            self.hits+=1
            require(self.hits==1,'unexpected second solver clock')
            a,b,step=args
            offset=step-(a-self.origin)%step
            return np.r_[np.int64(a),np.arange(a+offset,b,step,dtype=np.int64)]
        return np.arange(*args,**kw)


def directed(sim,real,sign):
    require(sign in (-1,1),'unknown direction')
    return sign*((sim-real+180.)%360.-180.)


def interpolate(t,y,when):
    require(t[0]<=when<=t[-1] and len(t)==len(y) and np.all(np.diff(t)>0),'outside endpoints')
    if y.ndim==1:
        return float(np.interp(when,t,y))
    return np.array([np.interp(when,t,col) for col in y.T])


LEG=np.array([not k.endswith('foot_joint') for k in dyn.JOINTS])
LEGS=np.array(dyn.JOINTS)[LEG].tolist()
WHEELS=np.array(dyn.JOINTS)[~LEG].tolist()
CALF=LEGS.index('RL_calf_joint')


def start(c,w,lead):
    sw=c['switch']
    q=c['t0'] if lead is None else sw-lead*MS
    t=int(w['send_ns'][preceding(w['send_ns'],q)])
    idx=causal(w,t)
    require(c['t0']<=t<=q and q-t<dyn.MAX_GAP_NS['state'],'unknown or stale state')
    end=int(sw+1000*MS)
    h=dyn.inputs(dict(w,t0_ns=t,t1_ns=end),history_ns=4*MS)
    for key in ('q','dq'):
        np.testing.assert_array_equal(h[2][key],w[key][idx['state']])
    np.testing.assert_array_equal(h[2]['imu'],w['raw_imu'][idx['imu']])
    tc.check_heart(w['raw_target'][h[7]:h[7]+len(h[3]),:,6])
    require(not tc.audit(w,t,end)['issues'] and h[3][0]<=t-4*MS,'invalid start')
    return h,dict(requested_ns=int(q),start_ns=t,ages=h[6],indices=idx,history_sha256=tc._digest(h))


def integrate(c,h,card,bot,phase):
    origin=c['t0'] if phase=='original' else h[0]
    grid=Phase(origin,h[0],h[1])
    with patch.object(dyn,'STEP_NS',STEP),patch.object(dyn,'np',grid):
        fp=dyn.model_fingerprint(bot)
        sim=dyn.simulate(bot,*h[:5],parameters=card['effective_parameters'])
    require(grid.hits==1,'missing clock insertion')
    t=sim['t_ns']
    require(t[0]==h[0] and t[-1]==h[1] and np.all(np.diff(t)>0) and np.diff(t).max()<=STEP,
            'grid error')
    events=n.clock(h[0],h[1],h[3],h[4],STEP)
    # Keep every true change, including ones exactly on the alternative local lattice.
    transitions=np.any(np.diff(h[4],axis=0)!=0,axis=2)
    changed=np.concatenate([h[3][1:][transitions[:,j]]+d for j,d in enumerate(LATENCY)])
    common=np.arange(origin,h[1],STEP,dtype=np.int64)
    expected=np.unique(np.r_[h[0],common[common>=h[0]],changed[(changed>=h[0])&(changed<=h[1])],h[1]])
    if origin==h[0]:
        np.testing.assert_array_equal(events,expected)
    np.testing.assert_array_equal(expected,t)
    for j,d in enumerate(LATENCY):
        ids=np.searchsorted(h[3],t-d,side='right')-1
        require(ids[0]>=0 and np.array_equal(ids,sim['effective_command_index'][:,j]),'wrong MIT queue')
    return sim,fp


def series(c,h,sim):
    sw=c['switch']
    ref=h[5]
    jt=ref['tj']-sw
    it=ref['tu']-sw
    g=sim['t_ns']-sw
    ts=jt>=0
    mask=it>=0
    require(ts.sum()>0 and mask.sum()>0 and 0 in g,'missing switch')
    def at(key):
        return np.stack([np.interp(jt[ts],g,col) for col in sim[key].T],axis=1)
    imuq=ref['imu'][:,6:10]
    swq=quaternion_at(it,imuq,np.array([0]))
    simq=quaternion_at(g,sim['quat_xyzw'],np.r_[0,it[mask]])
    realq=np.concatenate([swq,imuq[mask]])
    simyaw,simtilt,proj=euler(simq)
    realyaw,realtilt,rproj=euler(realq)
    require(np.minimum(proj,rproj).min()>.1,'yaw singularity')
    q,dq=at('q'),at('dq')
    return dict(imu_ns=it[mask],state_ns=jt[ts],real_quat=realq,sim_quat=simq,
                real_tilt=realtilt,sim_tilt=simtilt,real_yaw=realyaw,sim_yaw=simyaw,
                real_q=ref['q'][ts][:,LEG],sim_q=q[:,LEG],
                real_wheel=ref['dq'][ts][:,~LEG],sim_wheel=dq[:,~LEG],
                real_q_sw=interpolate(jt,ref['q'],0)[LEG],sim_q_sw=sim['q'][g==0][0,LEG],
                real_wheel_sw=interpolate(jt,ref['dq'],0)[~LEG],sim_wheel_sw=sim['dq'][g==0][0,~LEG],
                mit_ns=h[3]-sw,mit=h[4],grid=g,initial_imu=h[2]['imu'],initial_q=h[2]['q'],
                initial_dq=h[2]['dq'])


def match(c,v,fp):
    path=n.DEST/f"{c['name']}-{STEP}.json"
    ix=tc.read(n.DEST/'index.json')
    require(tc.sha(path)==ix['files'][path.name],'SR13 hash mismatch')
    old=tc.read(path)
    path=path.with_suffix('.npz')
    require(old['fingerprint']==fp and tc.sha(path)==old['curve_sha256'],'SR13 plant mismatch')
    with np.load(path,allow_pickle=False) as prior:
        offset=c['switch']-c['anchor']
        for key in ('state_ns','imu_ns'):
            x=prior[key]-offset
            k=(x>=0)&(x<=1000*MS)
            np.testing.assert_array_equal(x[k],v[key])
            for field in (('q','wheel') if key=='state_ns' else ('quat','tilt')):
                for tag in ('real','sim'):
                    name=tag+'_'+field
                    np.testing.assert_array_equal(prior[name][k],v[name][int(key=='imu_ns'):])
    return True


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def stats(v,sign):
    y=directed(v['sim_yaw'],v['real_yaw'],sign)
    q=v['sim_q']-v['real_q']
    dq=v['sim_wheel']-v['real_wheel']
    q0=v['sim_q_sw']-v['real_q_sw']
    d0=v['sim_wheel_sw']-v['real_wheel_sw']
    axes=np.sqrt(np.mean(q*q,axis=0))
    wheels=np.sqrt(np.mean(dq*dq,axis=0))
    return dict(imu_n=len(y)-1,state_n=len(q),last_imu_ms=float(v['imu_ns'][-1]/MS),
                excess_switch_deg=float(y[0]),excess_last_deg=float(y[-1]),
                extra_since_switch_deg=float(y[-1]-y[0]),yaw_rmse_deg=rms(y[1:]),
                incremental_yaw_rmse_deg=rms(y[1:]-y[0]),tilt_rmse_deg=rms((v['sim_tilt']-v['real_tilt'])[1:]),
                leg_switch_axis=LEGS[np.argmax(abs(q0))],leg_switch_max_rad=float(abs(q0).max()),
                calf_RL_switch_rad=float(q0[CALF]),calf_RL_rmse_rad=float(axes[CALF]),
                leg_rmse_rad=rms(q),worst_leg=LEGS[axes.argmax()],worst_leg_rad=float(axes.max()),
                wheel_switch_rms_rad_s=rms(d0),wheel_rmse_rad_s=rms(dq),
                worst_wheel=WHEELS[wheels.argmax()],worst_wheel_rad_s=float(wheels.max()))


def pre(c,h,sim,v,sign):
    """Preserve absolute orientation and drift throughout the initial stationary interval."""
    sw=c['switch']
    ref=h[5]
    g=sim['t_ns']-sw
    it=ref['tu']-sw
    jt=ref['tj']-sw
    im=(it>=g[0])&(it<0)
    ji=jt<0
    x=it[im]
    y=jt[ji]
    a=euler(quaternion_at(g,sim['quat_xyzw'],x))[0]
    b=euler(ref['imu'][im,6:10])[0]
    angle=directed(a,b,sign)
    real_calf=ref['q'][ji,5]
    sim_calf=np.interp(y,g,sim['q'][:,5])
    v.update(pre_imu_ns=x,pre_state_ns=y,pre_real_yaw=b,pre_sim_yaw=a,
             pre_real_calf=real_calf,pre_sim_calf=sim_calf)
    initial=euler(h[2]['imu'][None,6:10])[0][0]
    return dict(start_imu_deg=float(initial),sim_drift_to_switch_deg=float(
                    directed(v['sim_yaw'][0],initial,sign)),
                real_drift_to_switch_deg=float(directed(v['real_yaw'][0],initial,sign)),
                pre_peak_deg=float(abs(angle).max()),calf_RL_pre_peak_rad=float(abs(sim_calf-real_calf).max()))


def setup():
    return dict(native_index=tc.sha(n.DEST/'index.json'),card=n.contract(),
                source_sha256=tc.sha(Path(__file__)),step=STEP,leads=list(LEADS),
                independent=False,physical_transfer=False)


def run_case(args):
    name,lead,phase,folder=args
    c,h0=n.source(name)
    card,bot=tc.plant()
    _,w=tc.native(tc.SOURCE,name)
    h,info=start(c,w,lead)
    sw=c['switch']
    take=(h0[3]>=h[3][0])&(h0[3]<=h[1])
    np.testing.assert_array_equal(h[3],h0[3][take])
    np.testing.assert_array_equal(h[4],h0[4][take])
    sim,fp=integrate(c,h,card,bot,phase)
    v=series(c,h,sim)
    matched=match(c,v,fp) if lead is None else False
    sign=int(np.sign(c['aux']['yaw']))
    label='t0' if lead is None else str(lead)
    key=f'{name}-{label}-{phase}'
    row=dict(case=name,phase=phase,start=label,actual_lead_ms=(sw-h[0])/MS,
             imu_age_ms=info['ages']['imu']/MS,mit_age_ms=info['ages']['target']/MS,
             **pre(c,h,sim,v,sign),**stats(v,sign))
    f=folder/f'{key}.npz'
    np.savez_compressed(f,**v)
    rec=dict(summary=row,step_ns=STEP,sign=sign,trial_status='aborted',independent=False,
             physical_transfer=False,switch_ns=int(sw),finish_ns=int(h[1]),model=fp,
             source_sha256=c['meta']['native_sha256'],matched=matched,initial=info,
             trace_sha256=tc.sha(f))
    write(f.with_suffix('.json'),rec)
    print(key,matched,*(round(row[x],5) for x in ('excess_switch_deg','extra_since_switch_deg',
          'calf_RL_switch_rad','wheel_rmse_rad_s')),flush=True)
    return rec


def get(folder,name,lead,phase):
    label='t0' if lead is None else str(lead)
    f=folder/f'{name}-{label}-{phase}.npz'
    rec=tc.read(f.with_suffix('.json'))
    require(tc.sha(f)==rec['trace_sha256'] and rec['trial_status']=='aborted' and
            not (rec['independent'] or rec['physical_transfer']),'artifact drift')
    with np.load(f,allow_pickle=False) as stream:
        return rec,dict(stream)


def collect(folder,check):
    results=[]
    axes=[]
    differences=[]
    for name in tc.CASES:
        c,h=n.source(name)
        sw=c['switch']
        baseline,ref=get(folder,name,None,'original')
        require(baseline['matched'] and match(c,ref,baseline['model']),'unverified baseline')
        for lead in LEADS:
            main=None
            for phase in (['original','local'] if lead else ['original']):
                r,v=get(folder,name,lead,phase)
                row=r['summary']
                require(all(row[k]==x for k,x in stats(v,r['sign']).items()),'changed score')
                require(abs(row['excess_switch_deg']-row['sim_drift_to_switch_deg']
                            +row['real_drift_to_switch_deg'])<1.e-9,'yaw anchor drift')
                for key in ('imu_ns','state_ns','real_q','real_wheel','real_quat','real_q_sw','real_wheel_sw'):
                    np.testing.assert_array_equal(ref[key],v[key])
                for key in ('mit_ns','mit'):
                    np.testing.assert_array_equal(v[key],ref[key][-len(v[key]):])
                if phase=='original':
                    main=(row,v)
                    np.testing.assert_array_equal(v['grid'][1:],ref['grid'][ref['grid']>v['grid'][0]])
                else:
                    for key in ('mit_ns','mit','initial_imu','initial_q','initial_dq'):
                        np.testing.assert_array_equal(main[1][key],v[key])
                    differences.append(dict(case=name,start=lead,**{k:row[k]-main[0][k] for k in
                        ('excess_switch_deg','excess_last_deg','extra_since_switch_deg','calf_RL_switch_rad',
                         'leg_rmse_rad','wheel_rmse_rad_s','yaw_rmse_deg')}))
                results.append(row)
                for k,group,unit in [('q',LEGS,'rad'),('wheel',WHEELS,'rad/s')]:
                    error=v['sim_'+k]-v['real_'+k]
                    initial=v['sim_'+k+'_sw']-v['real_'+k+'_sw']
                    for j,joint in enumerate(group):
                        axes.append(dict(case=name,start=row['start'],phase=phase,joint=joint,unit=unit,
                            switch_error=float(initial[j]),rmse=rms(error[:,j]),
                            max_error=float(abs(error[:,j]).max())))
    for filename,data in [('起算时刻对照.csv',results),('16轴同窗误差.csv',axes),('积分相位影响.csv',differences)]:
        n.table(folder,filename,data,check)


def perform(folder,check):
    frozen=setup()
    if not check:
        folder.mkdir(exist_ok=False)
        write(folder/'contract.json',frozen)
        with ProcessPoolExecutor(4) as pool:
            bases=list(pool.map(run_case,[(name,None,'original',folder) for name in tc.CASES]))
            require(all(x['matched'] for x in bases),'baseline failed')
            list(pool.map(run_case,[(name,lead,phase,folder) for name in tc.CASES
                   for lead in LEADS[1:] for phase in ('original','local')]))
        require(frozen==setup(),'source drift')
        collect(folder,False)
        write(folder/'index.json',dict(files={f.name:tc.sha(f) for f in sorted(folder.iterdir())},
                                      independent=False,physical_transfer=False))
    require(tc.read(folder/'contract.json')==frozen,'version mismatch')
    ix=tc.read(folder/'index.json')
    require(not ix['independent'] and not ix['physical_transfer'] and len(ix['files'])==60,'index mismatch')
    for path,sha in ix['files'].items():
        require(tc.sha(folder/path)==sha,'digest mismatch')
    collect(folder,True)
    print('verified 28 runs 448 axes',tc.sha(folder/'index.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generate',action='store_true')
    mode.add_argument('--check',action='store_true')
    args=parser.parse_args()
    perform(args.folder,args.check)
