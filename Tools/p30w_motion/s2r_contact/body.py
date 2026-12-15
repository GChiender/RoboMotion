"""Short continuous free-base integrations, observing immutable real MIT history only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
import numpy as np
import mujoco as mj
from .history import epochs,require,MS,sha,write,st,gravity,W,c
from .transfer import model,variants,csv_out
from s2r import yaw
from s2r_rgb.contact_static import up
from dynamics_score import quaternion_at

LEGS=[k for k in range(16) if k%4!=3]
D=st.dyn
RM=lambda x:np.mean(x*x,axis=0)**.5


def velocity(v,h):
    require(v.shape==(4,3) and h.shape==(4,) and np.all(np.isfinite(v)) and np.all(np.isfinite(h)),'kinematics')
    return -np.mean(v[h<=min(h)+.010],axis=0)


def estimate(m,d):
    # World linear velocity is unobserved. Select by geometry at t0 only, no load labels.
    mj.mj_comPos(m,d)
    dist=[]
    vel=[]
    jac=np.empty((3,m.nv))
    for i in c.ids(m):
        axis=d.geom_xmat[i,[2,5,8]]
        radial=np.array([0.,0.,1.])-axis*axis[2]
        pt=d.geom_xpos[i]-c.RADIUS*radial/np.linalg.norm(radial)
        mj.mj_jac(m,d,jac,None,pt,m.geom_bodyid[i])
        vel.append(jac@d.qvel)
        dist.append(pt[2]-abs(axis[2])*c.HALF)
    return velocity(np.array(vel),np.array(dist))


def imu_index(x,i):
    a=x['t'][i]
    idx=x['tu'].searchsorted(a,'right')-1
    while idx>=0 and x['hu'][idx]>x['hs'][i]:idx-=1
    require(idx>=0 and 0<=a-x['tu'][idx]<=10*MS,'causal initial IMU')
    return idx


def relative(q,dq,qref,dqref):
    err=q-qref
    err[:,W]=dq[:,W]-dqref[:,W]
    return err


def segment(bot,par,x,i,n,move=True,loads=False):
    a,b=map(int,x['t'][[i,i+n]])
    state=x['state'][i]
    r=imu_index(x,i)
    ix=x['tc'].searchsorted(a-12*MS,'right')-1
    stop=x['tc'].searchsorted(b,'right')
    require(ix>=0 and ix<stop and x['tu'][r]<=a,'history')
    clock=x['tc'][ix:stop]
    cmd=x['u'][ix:stop]
    init=gravity.initial(dict(imu=x['imu'][r],q=state[:,0],dq=state[:,1]),x['R'])
    start=D.ground_height
    speed=[]
    def launch(m,d):
        height=start(m,d)
        require(not speed and not d.qvel[:3].any(),'start state')
        if move:d.qvel[:3]=estimate(m,d)
        speed.append(d.qvel[:3].copy())
        return height
    normal=[]
    advance=mj.mj_step
    wheels=c.ids(bot.model)
    def log(m,d):
        advance(m,d)
        if loads:
            normal.append(c.normals(m,d,wheels))
    with patch.object(D,'ground_height',launch),patch.object(mj,'mj_step',log if loads else advance):
        sim=D.simulate(bot,a,b,init,clock,cmd,par)
    tick=sim['t_ns']
    lag=D.parameter_arrays(par)[0]
    np.testing.assert_array_equal(sim['effective_command_index'],st.effective(tick,clock,lag))
    require(tick[0]==a and tick[-1]==b and np.diff(tick).max()<=500000 and len(speed)==1,'time')
    sim=gravity.sensor(sim,x['R'])
    tx=tick-a
    def interp(z,k):
        return np.column_stack([np.interp(z,tx,u) for u in sim[k].T])
    sl=slice(i+1,i+n+1)
    tt=x['t'][sl]-a
    imu=(x['tu']>a)&(x['tu']<=b)
    ti=x['tu'][imu]-a
    gyro=interp(ti,'gyro')-x['imu'][imu,3:6]
    body=quaternion_at(tx,sim['quat_xyzw'],ti)
    truth=x['imu'][imu,6:10]
    tilt=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',up(body),up(truth)),-1,1)))
    heading=np.degrees(yaw(np.vstack([x['imu'][r,6:10],body]))-yaw(np.vstack([x['imu'][r,6:10],truth])))[1:]
    feedback=x['state'][sl]
    err=relative(interp(tt,'q'),interp(tt,'dq'),feedback[:,:,0],feedback[:,:,1])
    trace=dict(ns=x['t'][sl],imu_ns=x['tu'][imu],q_or_v_error=err,gyro_error=gyro,tilt=tilt,
           yaw_error=heading,label=x['label'][sl],initial_xyz_rate=np.array(speed),
           base_xyz=interp(tt,'base_xyz'),initial_imu=np.array([r]),start_ns=np.array([a]))
    if loads:
        require(len(normal)==len(tx)-1,'load count')
        trace['normal']=np.array(normal)[tx.searchsorted(tt,'left')-1]
    return trace


def load(src,name):
    meta=json.loads((src/'inputs.json').read_text())['data'][name]
    file=src/meta['file']
    require(sha(file)==meta['sha256'],'changed input')
    with np.load(file) as f:return dict(f)


def summary(d):
    z=d['q_or_v_error']
    v=RM(z)
    return dict(n=len(z),passed=int(sum(v<=np.tile([.02,.02,.02,.15],4))),worst_leg=float(v[LEGS].max()),
         worst_wheel=float(v[W].max()),gyro=float(RM(d['gyro_error']).max()),
         tilt=float(RM(d['tilt'])),peak=float(max(d['tilt'])),yaw=float(RM(d['yaw_error'])),
         position=float(np.mean(z[:,LEGS]**2)**.5),speed=float(np.mean(z[:,W]**2)**.5))


def join(seq):
    return {k:np.concatenate([d[k] for d in seq]) for k in seq[0]}


def one(job):
    src,out,name,key,p,base,move=job
    x=load(src,name)
    t=x['t']
    indices=epochs(t,t[0],t[-1],100)
    bot,par=model(p,base)
    parts=[segment(bot,par,x,i,100,move,True) for i in indices]
    d=join(parts)
    require(np.all(np.diff(d['ns'])>0) and np.all(np.diff(d['imu_ns'])>0),'repeated')
    file=out/f'{name}_{key}.npz'
    with file.open('xb') as f:np.savez_compressed(f,**d)
    return dict(source=name,key=key,n_windows=len(parts),**summary(d),file=file.name,sha256=sha(file))


def run(src,fit,out):
    out.mkdir()
    p=variants(json.loads(fit.read_text()))
    spec={k:(p[k],'sr9',True) for k in ('stock','fit0','fit1','motor','drag','rotor','delay')}
    for k in ('stock','fit1'):
        spec['width_'+k]=(p[k],'width',True)
        spec['zero_'+k]=(p[k],'sr9',False)
    groups=list(json.loads((src/'inputs.json').read_text())['data'])
    jobs=[(src,out,name,k,*u) for name in groups for k,u in spec.items()]
    write(out/'plan.json',dict(n=len(jobs),inputs=sha(src/'inputs.json'),fit=sha(fit),code=sha(Path(__file__)),
        groups=groups,spec=spec,steps=100))
    with ProcessPoolExecutor(max_workers=6) as pool:results=list(pool.map(one,jobs))
    csv_out(out/'分段积分.csv',results)
    for tag in ['D1','D2','C']:
        for k in spec:
            m=[r for r in results if r['source'].startswith(tag) and r['key']==k]
            print(tag,k,*(round(float(np.mean([q[v] for q in m])),4) for v in
                ('position','speed','gyro','tilt','yaw','passed')))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
