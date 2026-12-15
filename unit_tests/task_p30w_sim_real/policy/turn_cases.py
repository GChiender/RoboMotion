"""SR11 offline comparison. Separate recorded observations from closed-loop inference."""
import copy
from pathlib import Path
import sys

import numpy as np

from turn_driver import Driver, HERE, MS, sensor_rows, schedule, SCALE
sys.path.insert(0,str(HERE.parent/'intake'))
from replay_group import _load, _digest, dyn, sha, read, history, compare, audit, check_heart, check_imu
from experiment import native, observe
from view_p30w import SOURCE

OUT=SOURCE/'策略与实机指令复核'
CASES=['原地右转60度_001','原地右转60度_002','原地左转60度_002','原地左转60度_003']
ARCHIVE=SOURCE/'支撑与响应复验/补充'
PHASES=['pre','start','entry','drive','release','rest','all']


def plant():
    card,models=_load(SOURCE)
    return card,models['ref_j']


def gravity(q):
    x,y,z,r=(q/np.linalg.norm(q,axis=-1,keepdims=True)).T
    return -np.stack([2*(x*z-y*r),2*(y*z+x*r),1-2*(x*x+y*y)],axis=-1)


def require(value,msg):
    if not value:
        raise ValueError(msg)


def load_case(name):
    if name not in CASES:
        raise ValueError('only the four archived development records')
    meta,w=native(SOURCE,name)
    a=meta['anchors'][0]
    sr9=ARCHIVE/'curves'/f'{name}-ref_j.json'
    ix=read(ARCHIVE/'index.json')
    require(sha(sr9)==ix['table'][name]['ref_j'],'SR9 trace drift')
    ref=read(sr9)
    cmd=OUT/'仲裁核验'
    aux=next(r for r in read(cmd/'audit.json')['rows'] if r['name']==name)
    packet=cmd/f'{name}.npz'
    require(aux['native_sha256']==meta['native_sha256']==ref['input_sha256']
            and aux['npz_sha256']==sha(packet) and aux['run_uuid']==meta['trial']['run_uuid']
            and aux['execution_status']==meta['trial']['execution_status']=='aborted'
            and meta['session']=='C' and meta['kind']=='turn' and a==ref['anchor_ns'],
            'source identities or aborted status differ')
    with np.load(packet,allow_pickle=False) as data:
        se=dict(data)
    t=w['raw_target_send_ns']
    u=w['raw_target']
    proof,inp=observe(w,meta,a,0)
    require(inp is not None and not proof['issues'] and not audit(w,t[0],t[-1])['issues'],
            'invalid state or timing')
    check_heart(u[:,:,6])
    check_imu(w['raw_imu_send_ns'],w['raw_imu'])
    hist=history(w,inp)
    require(_digest(inp)==ref['window']['command_sha256'] and _digest(hist)==ref['history_sha256'],
            'different command history')
    # Phase is observed solely in the preceding stationary interval.
    t0,end=inp[:2]
    prefix=u[t<=t0,:,:6]
    first=int(np.flatnonzero(np.any(np.diff(prefix,axis=0)!=0,axis=(1,2)))[0]+1)
    ids,walking,yaw=schedule(t,first,se['send_ns'],se['velocity'])
    ticks=t[ids]
    warm=int(np.searchsorted(ticks,t0,side='right'))
    require(warm>=4 and not walking[:warm].any(),'insufficient stand history')
    # Check the prediction AFTER generating it, never fill missing modes from recorded outputs.
    changes=np.flatnonzero(np.any(np.diff(u[:,:,:6],axis=0)!=0,axis=(1,2)))+1
    require(np.array_equal(ids,changes) and np.array_equal(walking,u[ids,0,5]==110),
            'unexpected policy timing or switch')
    jt,gt=w['send_ns'],w['raw_imu_send_ns']
    ji=sensor_rows(jt,ticks,4*MS)
    gi=sensor_rows(gt,ticks,10*MS)
    require(np.all(w['state_order'][ji]<w['raw_target_order'][ids])
            and np.all(w['raw_imu_order'][gi]<w['raw_target_order'][ids]),'out-of-order feedback')
    imu=w['raw_imu'][gi]
    require(np.max(abs(np.linalg.norm(imu[:,6:10],axis=1)-1))<.05,'invalid quaternion')
    d=Driver()
    order=np.asarray([dyn.JOINTS.index(n) for n in d.walk.names])
    actual=u[ids][:,order,:6]
    prior=u[ids-1][:,order,:6]
    # Explicitly retain the original board SE2 stream and use a strictly earlier packet.
    raw=se['velocity'][se['send_ns'].searchsorted(ticks)-1,2]
    start,zero=[int(aux[k]['se2_board_ns']) for k in ('start','stop')]
    require(zero==meta['tail']['zero_echo_board_ns'],'SE2 echo mismatch')
    switch=int(ticks[walking][0])
    stand=int(ticks[np.flatnonzero(walking)[-1]+1])
    bounds=[start,switch,switch+100*MS,zero,zero+200*MS]
    phase=np.searchsorted(bounds,ticks,side='right')
    return dict(name=name,meta=meta,reference=ref,aux=aux,order=order,first=first,t=t,ids=ids,
                ticks=ticks,mode=walking,yaw=yaw,raw=raw,phase=phase,warm=warm,
                actual=actual,prior=prior,state_time=jt[ji],imu_time=gt[gi],q=w['q'][ji][:,order],
                dq=w['dq'][ji][:,order],omega=imu[:,3:6],gravity=gravity(imu[:,6:10]),
                t0=t0,end=end,anchor=a,initial=hist[2],real=inp[5],bounds=bounds,
                switch=switch,stand=stand,pre_t=hist[3][hist[3]<=t0],pre_u=hist[4][hist[3]<=t0])


def step_observed(d,c,k,teacher,raw):
    prior=c['pre_u'][-1,c['order']] if k==c['warm'] else (c['prior'][k] if teacher else None)
    yaw=c['raw'][k] if raw and c['mode'][k] else c['yaw'][k]
    return d.step(c['mode'][k],c['omega'][k],c['gravity'][k],c['q'][k],c['dq'][k],yaw,
                  previous=prior)


def predict(c,kind):
    require(kind in ('one','raw','copy','recurrent'),'unknown observation mode')
    d=Driver('repeat' if kind=='copy' else 'zero')
    out=[]
    for k in range(len(c['ticks'])):
        command=step_observed(d,c,k,kind!='recurrent' or k<=c['warm'],kind=='raw')
        if k>=c['warm']:
            out.append(command)
    return np.stack(out)


def score_mit(c,out):
    i=c['warm']
    ids=slice(i,i+len(out))
    actual=c['actual'][ids]
    delta=out-actual
    require(np.isfinite(delta).all() and np.array_equal(delta[:,:,2:],np.zeros_like(delta[:,:,2:]))
            and np.all(delta[:,:12,1]==0) and np.all(delta[:,12:,0]==0),'changed MIT semantics')
    results={}
    for p,phase in enumerate(PHASES):
        take=c['phase'][ids]==p if phase!='all' else np.ones(len(out),bool)
        if not take.any():
            continue
        q=delta[take,:12,0]
        v=delta[take,12:,1]
        results[phase]=dict(n=int(take.sum()),max_q=float(abs(q).max()),max_wheel=float(abs(v).max()),
                            leg_rmse_rad=float(np.sqrt(np.mean(q*q))),
                            wheel_rmse_rad_s=float(np.sqrt(np.mean(v*v))),
                            axis_rmse=np.sqrt(np.mean(np.c_[q,v]**2,axis=0)).tolist(),
                            within_numerical=int(((abs(q).max(1)<=1e-6)&(abs(v).max(1)<=1e-5)).sum()))
    return results


def rolling(c,card,bot,end):
    """Never feed back a recorded state after t0. Only timestamps and the SE2 schedule survive."""
    t0=c['t0']
    require(t0<end<=c['end'] and dyn.model_fingerprint(bot)==card['profiles']['ref_j']['fingerprint'],
            'wrong plant or interval')
    order=c['order']
    reverse=np.argsort(order)
    delay,drag=dyn.parameter_arrays(card['effective_parameters'])
    require(np.array_equal(delay,np.tile([4*MS,0,0,0],4)),'unexpected delay profile')
    driver=Driver()
    warm=c['warm']
    for k in range(warm):
        step_observed(driver,c,k,True,False)
    ticks=c['ticks'][warm:np.searchsorted(c['ticks'],end,side='right')]
    # All policy changes reach non-hip joints immediately and hip joints four ms later.
    before=c['pre_t']
    times=np.r_[before,ticks]
    frames=np.zeros((len(times),16,6))
    frames[:len(before)]=c['pre_u']
    prefix_change=np.any(np.diff(c['pre_u'][:,::4,:],axis=0)!=0,axis=(1,2))
    events=np.r_[ticks,ticks+4*MS,before[1:][prefix_change]+4*MS]
    grid=np.unique(np.r_[np.arange(t0,end,dyn.STEP_NS,dtype=np.int64),
                         events[(events>=t0)&(events<=end)],np.int64(end)])
    active=times.searchsorted(grid[:,None]-delay,'right')-1
    require(active.min()>=0,'insufficient history')
    m=copy.copy(bot.model)
    mj=dyn.mj
    d=mj.MjData(m)
    joint=[m.joint(n).id for n in dyn.JOINTS]
    qi,vi=m.jnt_qposadr[joint],m.jnt_dofadr[joint]
    ai=[m.actuator('motor_'+n).id for n in dyn.JOINTS]
    m.dof_damping[vi]+=drag
    initial=c['initial']
    quat=initial['imu'][[9,6,7,8]]
    d.qpos[:3]=0.
    d.qpos[3:7]=quat/np.linalg.norm(quat)
    d.qvel[3:6]=initial['imu'][3:6]
    d.qpos[qi],d.qvel[vi]=initial['q'],initial['dq']
    mj.mj_kinematics(m,d)
    d.qpos[2]=dyn.ground_height(m,d)
    state=np.empty((len(grid),39))
    cols=np.arange(16)
    def at(stamp,i):
        # Interpolate between simulated solver states available by this inference tick.
        j=int(grid.searchsorted(stamp))
        require(t0<=stamp<=grid[i] and j<=i,'noncausal state')
        if grid[j]==stamp:
            return state[j]
        alpha=(stamp-grid[j-1])/(grid[j]-grid[j-1])
        return state[j-1]+alpha*(state[j]-state[j-1])
    update=0
    for i,t in enumerate(grid):
        state[i,:16]=d.qpos[qi]
        state[i,16:32]=d.qvel[vi]
        state[i,32:35]=d.qvel[3:6]
        state[i,35:]=d.qpos[[4,5,6,3]]
        if update<len(ticks) and ticks[update]==t:
            k=warm+update
            x=at(c['state_time'][k],i)
            if c['imu_time'][k]<t0:
                require(update==0,'late prehistory')
                imu=initial['imu'][3:10]
            else:
                imu=at(c['imu_time'][k],i)[32:]
            frame=driver.step(c['mode'][k],imu[:3],gravity(imu[3:]),x[:16][order],
                              x[16:32][order],c['yaw'][k],c['pre_u'][-1,order] if update==0 else None)
            frames[len(before)+update]=frame[reverse]
            update+=1
        if t==end:
            break
        pos,vel,ff,kp,kd,cap=frames[active[i],cols].T
        cap=np.minimum(bot.limits,cap)
        d.ctrl[ai]=np.clip(ff+kp*(pos-state[i,:16])+kd*(vel-state[i,16:32]),-cap,cap)
        m.opt.timestep=(grid[i+1]-t)*1e-9
        mj.mj_step(m,d)
    require(update==len(ticks) and not any(x.number for x in d.warning),'integration error')
    # Send the generated commands through the independent, unchanged MIT replay engine.
    trace=dyn.simulate(bot,t0,end,initial,times,frames,parameters=card['effective_parameters'])
    for key,values in [('t_ns',grid),('q',state[:,:16]),('dq',state[:,16:32]),
                       ('effective_command_index',active)]:
        np.testing.assert_array_equal(trace[key],values)
    np.testing.assert_allclose(trace['gyro'],state[:,32:35],atol=1e-11,rtol=0)
    np.testing.assert_allclose(trace['quat_xyzw'],state[:,35:],atol=1e-11,rtol=0)
    return frames[len(before):,order],trace
