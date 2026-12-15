"""At switch time, start a fresh flat-ground MuJoCo state from a strict sensor prefix."""
from types import SimpleNamespace
import numpy as np
from s2r_horizon.tail import blend,require,p,ids,record
from s2r_horizon.drive_run import c,old as initial
from s2r_contact.policy_forecast import Feed,prior

mj=p.mj
TICK=500_000


def smooth(a,b,g,n):
    require(type(n) is int and n>1,'transition length')
    weight=np.minimum(np.arange(len(a))/n,1.)[:,None,None]
    s=weight**3*(10-15*weight+6*weight**2)
    dest=blend(a,b,g)
    return np.where(weight==1,dest,a+s*(dest-a))


def before(t,at,bound):
    require(t.ndim==1 and t.dtype.kind=='i' and np.all(np.diff(t)>0),'clock')
    j=int(t.searchsorted(at,'left'))-1
    require(j>=0 and 0<at-t[j]<=bound,'stale prefix')
    return j


def triggers(t,u):
    require(len(t)==len(u) and np.all(np.diff(t)>0),'target time')
    kd=u[:,3::4,4]
    require((kd==kd[:,:1]).all() and np.isin(kd,[3.,5.]).all(),'wheel modes')
    x=np.flatnonzero(np.diff(kd[:,0])==2)+1
    require(((t[x]-t[x-1])<=4_000_000).all() and (u[x,3::4,1]==0.).all(),'switch')
    return x.tolist()


def prefix(raw,at):
    # This is the only measured-state input. No present/post-trigger leg target or SE2 signal.
    out={}
    for key,n in [('imu',20),('state',20),('target',20)]:
        t=raw[key+'_board_ns']
        end=t.searchsorted(at,'left')
        start=max(0,end-n)
        out[key+'_board_ns']=t[start:end].copy()
        out[key]=raw[key][start:end].copy()
    return out


def observation(history,at,order):
    it=history['imu_board_ns']; jt=history['state_board_ns']
    i=before(it,at,10_000_000);j=before(jt,at,4_000_000)
    s=history['imu'][i];q=history['state'][j,order]
    require(np.isfinite(s).all() and .99<np.linalg.norm(s[6:10])<1.01,'orientation')
    require(np.isfinite(q).all() and (q[:,5]==4096).all() and (q[:,6]==0).all(),'health')
    return s,q,int(at-it[i]),int(at-jt[j])


def lift(w,h,at,order,names,bias):
    s,q,ia,ja=observation(h,at,order)
    model=w.model;d=mj.MjData(model)
    d.qpos[:3]=0.
    d.qpos[3:7]=s[[9,6,7,8]]/np.linalg.norm(s[6:10])
    d.qpos[w.qi]=q[:,0]
    d.qvel[3:6]=s[3:6];d.qvel[w.vi]=q[:,1]
    mj.mj_forward(model,d)
    d.qpos[2]=c.s.state.dyn.ground_height(model,d)+bias
    mj.mj_forward(model,d)
    ids_={model.geom(name[:2]+'_foot_0').id:i for i,name in enumerate(names[-4:])}
    axis,v,g=initial.drive.constraints(model,d,ids_)
    speed,sigma,_=initial.hypothesis.estimate(v[None,:],g[None,:])
    d.qvel[:2]=axis*speed
    mj.mj_forward(model,d)
    return d,dict(imu_age_ns=ia,joint_age_ns=ja,speed=speed,sigma=sigma,height=d.qpos[2],
                  gap_min=g.min(),gap_max=g.max(),contacts=d.ncon)


def gravity(q):
    mat=np.empty(9)
    mj.mju_quat2Mat(mat,q)
    return -mat.reshape(3,3)[2]


def forecast(w,h,at,order,names,bias,delay,n,first=None,hold=False):
    # Only a new stand actor, independent of all hidden state in the old simulation.
    require(set(h)=={k+j for k in ('state','target','imu') for j in ('','_board_ns')}
            and all(h[k][-1]<at for k in h if k.endswith('_ns')),'prefix only')
    require(n%40==0 and delay.shape==(16,) and (delay>=0).all() and delay.max()<40,'ticks')
    d,meta=lift(w,h,at,order,names,bias)
    a=SimpleNamespace(data=d,qi=w.qi,vi=w.vi)
    feed=Feed(prior.Driver('zero'),'limited')
    require(list(feed.driver.walk.names)==list(names),'joint names')
    tm=h['target_board_ns']; before(tm,at,4_000_000)
    prev=h['target'][:,order,:6]
    require(np.isfinite(prev).all(),'old MIT')
    s=before(h['imu_board_ns'],at-5_000_000+1,10_000_000)
    j=before(h['state_board_ns'],at-2_000_000+1,4_000_000)
    imu=h['imu'][s]
    q=h['state'][j,order]
    require((q[:,5]==4096).all() and (q[:,6]==0).all(),'observation health')
    obs=imu[3:6],gravity(imu[[9,6,7,8]]/np.linalg.norm(imu[6:10]))
    state=q[:,0],q[:,1]
    rows=[record(a)];contact=[];commands=[];clipped=0
    for k in range(n):
        if k%40==0:
            act=feed.action(False,*obs,*state,np.zeros(3))
            if k==0 and first is not None:act=first.copy()
            if hold and k:act=commands[0]
            commands.append(act)
        if k%40==30:obs=d.qvel[3:6].copy(),gravity(d.qpos[3:7])
        if k%40==36:state=d.qpos[w.qi].copy(),d.qvel[w.vi].copy()
        age=k%40
        if age<delay.max():
            if k<40:
                old_id=tm.searchsorted(at+(k-delay)*TICK,'right')-1
                require(old_id.min()>=0,'in-flight')
                prior_u=prev[old_id,np.arange(16)]
            else:prior_u=commands[-2]
            applied=np.where((delay>age)[:,None],prior_u,act)
        else:applied=act
        x,v,ff,kp,kd,peak=applied.T
        lim=np.minimum(peak,w.limit)
        u=ff+kp*(x-d.qpos[w.qi])+kd*(v-d.qvel[w.vi])
        clipped+=int((abs(u)>lim).any())
        d.ctrl[w.ai]=np.clip(u,-lim,lim)
        mj.mj_step(w.model,d)
        contact.append(d.ncon)
        if age==39:rows.append(record(a))
    require(not any(x.number for x in d.warning) and np.isfinite(rows).all(),'solver')
    return np.array(rows),np.array(commands),np.array(contact),clipped,meta
