"""Forward forecasts, with no measured observations from the switch or later."""
from types import SimpleNamespace
import copy
import numpy as np
from s2r_contactfit import brake as b,settle
from s2r_contactfit.brake import mj,require,TICK
from . import gravity as g

MODES=('base','plane_normal','neg_normal','neg_plane','plane','normal','body','floor','flat',
       'lag5','free','soft','unload','velocity','all5','offset','warm','spin','plane_spin','plane_free')


def setup(world,h,at,order,names,par,mode):
    g.check(h,at)
    require(mode in MODES and set(h)=={k+j for k in ('state','target','imu')for j in ('','_board_ns')},'observation')
    w=copy.copy(world)
    w.model=copy.copy(world.model)
    model=w.model
    if mode in ('spin','plane_spin'):
        means=[model.geom(n[:2]+'_foot_0').id for n in names[-4:]]
        half=model.geom_size[means,1]
        require((half==half[0]).all(),'unequal wheels')
        model.geom_condim[means]=4
        model.geom_friction[[0,*means],1]=.7*half[0]/2
    if mode in ('free','plane_free'):
        model.geom_friction[:,0]=1.e-6
    if mode=='soft':
        model.geom_solref[:,0]=.009
        model.geom_solimp[:,0]=.5
        model.geom_solimp[:,2]=.008
    src={k:v.copy() for k,v in h.items()}
    B=S=None
    if mode in ('plane_normal','neg_normal','neg_plane','plane','body','floor','warm','plane_spin','plane_free'):
        B=g.rotate(par[:2]) if mode!='floor' else np.eye(3)
        S=g.rotate(par[4:]) if mode!='body' else np.eye(3)
        if mode=='neg_plane':B,S=B.T,S.T
        model.opt.gravity[:]=S.T@model.opt.gravity
        r=src['imu'][-1]
        q=r[[9,6,7,8]];q/=np.linalg.norm(q)
        r[[9,6,7,8]],r[3:6]=g.mo(q,r[3:6],B,S,False)
    if mode=='flat':
        # Intentionally wrong orientation control. Preserve yaw, remove tilt.
        q=src['imu'][-1,6:10]
        a=settle.yaw(np.array([q,q]))[0]
        q[:]=[0.,0.,np.sin(.5*a),np.cos(.5*a)]
    if mode=='lag5':
        src['imu'][-1]=h['imu'][-2]
    if mode=='velocity':
        a=h['imu'][-2:,[9,6,7,8]]
        src['imu'][-1,3:6]=g.derivative(h['imu_board_ns'][-2:],a)[0]
    if mode in ('offset','warm'):
        age=(at-h['state_board_ns'][-1])*1.e-9
        require(0<age<.004,'state age')
        src['state'][-1,:,0]+=age*src['state'][-1,:,1]
    d,meta=b.lift(w,src,at,order,names,0 if mode=='unload' else -.003)
    vz,gap,ids=g.contact(model,d,names)
    if mode in ('plane_normal','normal','neg_normal','warm','plane_spin','plane_free'):
        d.qvel[2]=(-1 if mode=='neg_normal' else 1)*g.normal(vz,gap)
        mj.mj_forward(model,d)
    meta.update(vz=d.qvel[2],normal_est=g.normal(vz,gap),gap_span=np.ptp(gap),
                vz_residual=np.sqrt(np.mean((vz+d.qvel[2])**2)))
    return w,d,ids,meta,B,S


def forecast(eng,h,at,order,names,n,par,mode,frozen=None):
    # Prefix and requested horizon only. Mirror settled 50 Hz policy with 2 kHz integration.
    require(n%40==0 and n>=400,'horizon')
    w,d,ids,meta,B,S=setup(eng.world,h,at,order,names,par,mode)
    delay=eng.delay[:,0].copy()
    if mode=='all5':delay[:]=10
    actor=b.Feed(b.prior.Driver('zero'),'limited')
    require(list(actor.driver.walk.names)==list(names),'order')
    t=h['target_board_ns'];b.before(t,at,4_000_000)
    old=h['target'][:,order,:6]
    require(np.isfinite(old).all(),'mit')
    r=h['imu'][b.before(h['imu_board_ns'],at-5_000_000+1,10_000_000)]
    q=h['state'][b.before(h['state_board_ns'],at-2_000_000+1,4_000_000),order]
    require((q[:,5]==4096).all() and not q[:,6].any(),'fault before trigger')
    obs=r[3:6],b.gravity(r[[9,6,7,8]]/np.linalg.norm(r[6:10]))
    state=q[:,0],q[:,1]
    a=SimpleNamespace(data=d,qi=w.qi,vi=w.vi)
    def sense():
        q,v=d.qpos[3:7],d.qvel[3:6]
        if B is None:return q.copy(),v.copy()
        return g.mo(q,v,B,S,True)
    def record():
        z=b.record(a)
        z[3:7],z[7:10]=sense()
        return z
    rows=[record()]
    inputs=[]
    loads=np.zeros((400,4,5))
    up=-w.model.opt.gravity/np.linalg.norm(w.model.opt.gravity)
    H=[]
    applied=[]
    contacts=[]
    clipped=0
    for i in range(n):
        age=i%40
        if age==0:
            act=actor.action(False,*obs,*state,np.zeros(3))
            inputs.append(act)
        if age==30:
            ori,rate=sense()
            obs=rate,b.gravity(ori)
        if age==36:
            state=d.qpos[w.qi].copy(),d.qvel[w.vi].copy()
        if age<delay.max():
            if i<40:
                j=t.searchsorted(at+(i-delay)*TICK,'right')-1
                require(j.min()>=0,'old')
                prev=old[j,np.arange(16)]
            else:prev=inputs[-2]
            u=np.where((age<delay)[:,None],prev,act)
        else:u=act
        if frozen is not None:
            require(n==400 and frozen.shape==(400,16,6),'tape')
            u=frozen[i]
        if i<400:
            applied.append(u)
            H.append(g.momentum(w.model,d if i==0 else scratch,up))
        x,v,ff,kp,kd,peak=u.T
        limit=np.minimum(peak,w.limit)
        tau=ff+kp*(x-d.qpos[w.qi])+kd*(v-d.qvel[w.vi])
        clipped+=int((abs(tau)>limit).any())
        d.ctrl[w.ai]=np.clip(tau,-limit,limit)
        mj.mj_step(w.model,d)
        if i<400:
            for j,c in enumerate(d.contact):
                require(c.geom1==0 and c.geom2 in ids,'non-wheel')
                loads[i,ids.index(c.geom2)]+=g.wrench(w.model,d,j,up)
        contacts.append(d.ncon)
        if i<400 or age==39:rows.append(record())
        if i<400:
            # Compute kinematic features without touching the solver state.
            if i==0:scratch=mj.MjData(w.model)
            scratch.qpos[:],scratch.qvel[:]=d.qpos,d.qvel
            mj.mj_fwdPosition(w.model,scratch)
            if i==399:H.append(g.momentum(w.model,scratch,up))
    require(not any(x.number for x in d.warning) and np.isfinite(rows).all(),'solver')
    dense=np.array(rows[:401])
    coarse=np.concatenate([dense[::40],np.array(rows[401:]).reshape(-1,dense.shape[1])])
    require(len(coarse)==n//40+1,'count')
    return dict(dense=dense,coarse=coarse,commands=np.array(inputs),loads=loads,
                contacts=np.array(contacts),H=np.array(H),tape=np.array(applied)),meta,clipped
