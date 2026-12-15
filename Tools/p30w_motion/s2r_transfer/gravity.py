"""Causal pre-sit reference test. A fitted coordinate change is not an IMU extrinsic measurement."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,json
import numpy as np
import mujoco as mj
from s2r_rgb.contact_static import Geometry,fit_rot,up,unit,plane
from .stand import (read_case,prepare,_load,SOURCE,CASE,require,score_one,MS,write,sha,
    tables,dyn,effective,audit,check_imu,check_heart)


def select(t,h,a,ms):
    left,right=a-600*MS,a-50*MS
    mask=(t>=left)&(t<right)
    tx,hx=t[mask],h[mask]
    require(len(tx)>2 and tx[0]-left<=ms*MS and right-tx[-1]<=ms*MS
         and np.diff(tx).min()>0 and np.diff(hx).min()>=0 and np.diff(tx).max()<=ms*MS
         and np.diff(hx).max()<=20*MS,'gap or incomplete')
    return mask


def static(w,a,m):
    states=select(w['send_ns'],w['mono_ns'],a,4)
    imu=select(w['raw_imu_send_ns'],w['raw_imu_mono_ns'],a,10)
    cmd=select(w['raw_target_send_ns'],w['raw_target_mono_ns'],a,4)
    require(not audit(w,a-600*MS,a-50*MS-1)['issues'],'invalid status')
    check_imu(w['raw_imu_send_ns'][imu],w['raw_imu'][imu])
    check_heart(w['raw_target'][cmd,:,6])
    x=w['raw_imu'][imu]
    v=np.max(abs(w['dq'][states]))
    rate=np.linalg.norm(x[:,3:6],axis=1).max()
    acc=np.linalg.norm(x[:,:3].mean(0))
    require(v<.05 and rate<.03 and 9.5<=acc<=10.1,'not stationary')
    q=np.median(w['q'][states],axis=0)
    n,res=plane(*Geometry(m)(q))
    R,rx,ry=fit_rot(unit(up(x[:,6:]).mean(0)),n)
    return dict(sensor_to_body=R.tolist(),alpha_deg=rx,beta_deg=ry,plane_residual_mm=1000*res,
         qvel_peak=v,omega_peak=rate,mean_acc_norm=acc,imu_samples=len(x),state_samples=int(sum(states)),
         start_ns=a-600*MS,until_ns=a-50*MS,last_rx_ns=max(int(w[k+'mono_ns'][s][-1])
                for k,s in [('',states),('raw_imu_',imu),('raw_target_',cmd)]))


def rotate(q,R):
    require(np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),rtol=0,atol=1e-12),'not a rotation')
    if np.array_equal(R,np.eye(3)):return q.copy()
    mul=np.empty(4)
    mj.mju_mat2Quat(mul,R.ravel())
    x=q[:,[3,0,1,2]].copy()
    y=np.empty_like(x)
    for i,r in enumerate(x):mj.mju_mulQuat(y[i],r,mul)
    return y[:,[1,2,3,0]]


def initial(x,R):
    y={k:v.copy() for k,v in x.items()}
    y['imu'][6:10]=rotate(x['imu'][None,6:10],R.T)[0]
    y['imu'][:3]=R@x['imu'][:3]
    y['imu'][3:6]=R@x['imu'][3:6]
    return y


def sensor(sim,R):
    out=dict(sim,gyro=sim['gyro']@R,quat_xyzw=rotate(sim['quat_xyzw'],R))
    if 'acc' in sim:out['acc']=sim['acc']@R
    return out


def run_one(args):
    base,out,name,variant,fixed=args
    w,spans,_=read_case(base,name)
    card,bots=_load(SOURCE)
    bot=bots['ref_j']
    phases=spans[-2:]
    a=phases[0][1]
    obs,hist,proof=prepare(w,phases)
    local=static(w,a,bot.model)
    require(w['mono_ns'][w['send_ns'].searchsorted(obs[0])]>local['last_rx_ns']
            and local['until_ns']<=obs[0],'pre-action information leak')
    R=np.asarray({'nominal':np.eye(3),'B6_only':fixed['sensor_to_body'],
        'local':local['sensor_to_body']}[variant])
    params=card['effective_parameters']
    actual=dyn.simulate(bot,hist[0],hist[1],initial(hist[2],R),*hist[3:5],parameters=params)
    sim=sensor(actual,R)
    lag=dyn.parameter_arrays(params)[0]
    np.testing.assert_array_equal(sim['effective_command_index'],effective(sim['t_ns'],hist[3],lag))
    scores,edges,v=score_one(w,phases,obs,hist,sim)
    if variant=='nominal' and name!='A0':
        with np.load(out.parent/'原指令起坐'/(name+'_ref_j.npz')) as ref:
            for k in v:np.testing.assert_array_equal(v[k],ref[k])
    key=name+'_'+variant
    with (out/(key+'.npz')).open('xb') as f:
        np.savez_compressed(f,**v,sim_board_ns=sim['t_ns'],lag_ns=lag,cmd_board_ns=hist[3],
                command=hist[4],sensor_to_body=R,initial_imu=hist[2]['imu'])
    row=dict(segment=name,model=variant,scores=scores,pre=local,edges=edges,proof=proof,trace=key+'.npz')
    write(out/(key+'.json'),row)
    return row


def run(base,out):
    out.mkdir()
    src,spans,_=read_case(base,'B6')
    frozen=out/'frozen.json'
    fixed=static(src,spans[0][1],_load(SOURCE)[1]['ref_j'].model)
    write(frozen,dict(reference='B6',window=fixed,script=sha(Path(__file__)),inputs=sha(base/'sessions.json'),
                      variants=['nominal','B6_only','local'],method='preaction wheel-plane only'))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(run_one,[(base,out,n,tag,fixed) for n in CASE for tag in ('nominal','B6_only','local')]))
    for n in CASE:
        require(len({r['proof']['command_sha256'] for r in rows if r['segment']==n})==1,'stimulus mismatch')
    tables(out,rows)
    write(out/'summary.json',[{k:v for k,v in r.items() if k!='edges'} for r in rows])
    for r in rows:
        print(r['segment'],r['model'],[(z['passed'],z['passed_axes'],round(max(z['leg_rad']),4),
            round(max(z['wheel_rad_s']),4),round(z['gravity_rmse_deg'],3),
            round(z['gravity_max_deg'],3),round(max(z['gyro_rad_s']),4)) for z in r['scores'].values()])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
