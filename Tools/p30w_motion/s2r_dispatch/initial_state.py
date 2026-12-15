"""Offline contact-state reconstruction, using only strict pre-cut samples.

Each historical substep prescribes measured joint and orientation states. Translation remains free.
No recorded state is written into the prediction period.
"""
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_traction import speed
from s2r_contact import body
from s2r_rgb import contact
from s2r_initial.state import dyn
from s2r_settle import short
from s2r_rgb.inputs import require
from .initial import MODES,MS,strict,blend,elevation,support_load

STEP=500_000


def observed(pre,obs,at,order):
    u,t,c=[pre[k+'_board_ns'] for k in ('imu','state','target')]
    require(all(x[-1]<at for x in (u,t,c)) and obs['t']==at,'future reading')
    req=np.arange(at-120*MS,at+1,STEP,dtype=np.int64)
    query=np.minimum(at-1,req)
    s=strict(t,pre['state'][:,:,:2],at,query,4)[:,order]
    # Only the final IMU block is needed for interpolation. Resolve quaternion sign flips.
    start=max(0,u.searchsorted(req[0])-1)
    section=pre['imu'][start:,3:10].copy()
    q=section[:,3:]
    q[1:]*=np.cumprod(np.where((q[:-1]*q[1:]).sum(1)<0,-1.,1.))[:,None]
    g=strict(u[start:],section,at,query,10)
    quat=g[:,[6,3,4,5]]
    quat/=np.linalg.norm(quat,axis=1,keepdims=True)
    # MIT held at the most recent packet that has reached the given virtual driver.
    lag=np.repeat([4,0,0,0],4)*MS
    j=c.searchsorted(req[:,None]-lag,'right')-1
    require(j.min()>=0 and np.max(req[:,None]-lag-c[j])<=4*MS,'MIT history')
    commands=pre['target'][j,order,:6]
    start=u.searchsorted(obs['quiet']-600*MS)
    acc,_=speed.inertial(u[start:],pre['imu'][start:],obs['quiet'])
    v=speed.integral(u[start:],acc,.5)
    np.testing.assert_array_equal(v[-1],obs['velocity'])
    vi=u[start:].searchsorted(query,'right')-1
    require(vi.min()>=0,'velocity history')
    np.testing.assert_array_equal(s[-1],obs['state'])
    return s,quat,g[:,:3],commands,v[vi],float(acc[u[start:]>=at-15*MS,2].mean())


def prescribed(w,d,h,j):
    s,quat,omega,cmd=h[:4]
    d.qpos[3:7]=quat[j]
    d.qvel[3:6]=omega[j]
    d.qpos[w.qi]=s[j,:,0]
    d.qvel[w.vi]=s[j,:,1]
    p,v,ff,kp,kd,cap=cmd[j].T
    lim=np.minimum(w.limit,cap)
    d.ctrl[w.ai]=np.clip(ff+kp*(p-s[j,:,0])+kd*(v-s[j,:,1]),-lim,lim)


def history(w,h,duration):
    m=w.model
    d=mj.MjData(m)
    i=len(h[0])-1-duration*2
    prescribed(w,d,h,i)
    d.qpos[:3]=0
    d.qvel[:3]=h[4][i]
    mj.mj_kinematics(m,d)
    d.qpos[2]=dyn.ground_height(m,d)-.003
    for j in range(i,len(h[0])-1):
        prescribed(w,d,h,j)
        mj.mj_step(m,d)
    require(not any(g.number for g in d.warning),'warm integration')
    return np.r_[d.qvel[:3],d.qpos[2]]


def estimate(w,pre,obs,at,order):
    m=w.model
    require(m.opt.timestep==.0005 and list(w.delay)==[8]*4+[0]*12,'clock')
    h=observed(pre,obs,at,order)
    d=mj.MjData(m)
    prescribed(w,d,h,-1)
    d.qpos[:3]=0.
    mj.mj_kinematics(m,d)
    support=dyn.ground_height(m,d)
    roll=body.estimate(m,d)
    v=h[4][-1].copy()
    d.qvel[:3]=v
    def acc(z):
        d.qpos[2]=support+z
        d.qacc_warmstart[:]=0.
        mj.mj_forward(m,d)
        return float(d.qacc[2])
    depth=elevation(acc,h[-1])
    base=np.r_[0.,0.,v[2],-.003]
    options={'sr9':base,'zero':np.r_[0.,0.,0.,-.003],'xyz':np.r_[v,-.003],'roll':np.r_[roll,-.003],
        'mid':np.r_[v,-.0015],'level':np.r_[v,0.],'high':np.r_[v,.0015],'load':np.r_[v,depth]}
    unclipped=[]
    for length in (20,60,120):
        guess=history(w,h,length)
        guess[-1]-=support
        unclipped.append(float(guess[-1]))
        guess[-1]=np.clip(guess[-1],-.008,.010)
        options['warm'+str(length)]=guess
    x=options['warm60']
    options.update(speed60=np.r_[x[:3],base[-1]],depth60=np.r_[base[:3],x[-1]],blend60=blend(x,base,.5))
    depths=dict(depth20=options['warm20'][-1],depth120=options['warm120'][-1],depthload=depth)
    options.update({k:np.r_[base[:3],z] for k,z in depths.items()})
    for suffix in ('20','60','120','load'):
        options['half'+suffix]=blend(options['depth'+suffix],base,.5)
    mass=mj.mj_getTotalmass(m)
    def vertical(j):
        tmp=mj.MjData(m)
        prescribed(w,tmp,h,j)
        mj.mj_kinematics(m,tmp)
        mj.mj_comPos(m,tmp)
        mj.mj_comVel(m,tmp)
        mj.mj_subtreeVel(m,tmp)
        return float(tmp.subtree_linvel[m.body('base_link').id,2])
    target=support_load(mass,-m.opt.gravity[2],h[-1],vertical(-1)-vertical(-31))
    d.qvel[:3]=base[:3]
    def forces(z):
        acc(z)
        return contact.normals(m,d)
    for k,y in zip(('weight','accel','momentum'),target):
        z=elevation(lambda z:forces(z).sum(),y)
        options[k]=np.r_[base[:3],z]
    actual=pre['state'][-1]
    proxy=contact.geometry(m,dict(q=actual[None,:,0],v=actual[None,:,1],
           omega=h[2][-1:],attitude=h[1][-1:],effort=actual[None,:,2],mit=h[3][-1:,np.argsort(order)]))
    load_ref=np.clip(.5*(proxy['balance'][0]+proxy['command'][0]),0.,mass*-m.opt.gravity[2])
    z=min(np.linspace(-.008,0.,33),key=lambda a:np.sum((forces(a)-load_ref)**2))
    options['balance']=np.r_[base[:3],z]
    require(tuple(options)==MODES and np.isfinite(list(options.values())).all(),'initial candidates')
    # Initial loads are diagnostics from the prior MIT, before acceleration into the future.
    load=[]
    for candidate in options.values():
        d.qvel[:3]=candidate[:3]
        az=acc(candidate[-1])
        normal=contact.normals(m,d)
        load.append(np.r_[az,normal])
    return options,np.array(load),np.array([support,h[-1],*unclipped,*target,*load_ref])


def predict(req,t,guard,i,obs,clock,reset,seed):
    ground=dyn.ground_height
    def enter(m,d):
        original=ground(m,d)
        d.qvel[:3]=seed[:3]
        return original+(seed[3]+.003)
    # install places the original uncompressed wheel rim at z=-3 mm.
    # Matching its initial state exactly when seed is the baseline is a regression test.
    with patch.object(dyn,'ground_height',enter):
        return short.simulate(req,t,guard,i,obs,clock,None,reset)
