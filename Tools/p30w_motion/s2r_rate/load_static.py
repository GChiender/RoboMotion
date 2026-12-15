"""Independent of the dynamic score. Requires an unmeasured four-contact assumption."""
import numpy as np
import mujoco as mj
from s2r_support.plant import real,base,AXES,MS,require,sha
from s2r_support.short import coverage,counter
from s2r_passage.ground_raw import D,PINS
from s2r_pivot.grip_math import imugrid
from s2r_coast.load_contact import wheel_ids,points,jac
from s2r_coast.load_math import equilibrium,drive
from s2r_gapstudy.motion_run import held,LAG
from .load import best_static,OFFSETS

def quiet(key,data,world):
    r,_,grid,*_=data
    start=grid[0]+(-1200 if key=='D9' else -2800)*MS
    end=start+200*MS
    p=base.order(r['joint_names'],AXES)
    jt,mt,ct=[r[name] for name in ('send_ns','raw_target_send_ns','cmd_t')]
    j=coverage(jt,start,end,4*MS)
    sl=coverage(mt,start-max(LAG),end,4*MS)
    sl=slice(sl.start-1,sl.stop)
    u=r['raw_target'][sl][:,p]
    require(counter(u),'prehistory')
    c=ct.searchsorted(start,'right')-1
    commands=r['cmd'][c:ct.searchsorted(end)]
    q,dq=r['q'][j][:,p],r['dq'][j][:,p]
    w,quat=imugrid(jt[j],r['raw_imu_send_ns'],r['raw_imu'])
    require(c>=0 and len(q)==100 and len(commands)>0 and not commands.any() and
        abs(dq).max()<.05 and abs(w).max()<.05,'moving')
    if key=='C184':
        state=r['state'][j][:,p]
        np.testing.assert_array_equal(q,state[:,:,0])
        np.testing.assert_array_equal(dq,state[:,:,1])
        require((state[:,:,5]==4096).all(),'C status')
        effort=state[:,:,2]
    else:
        path=D/'备份/全场母源.npz'
        require(sha(path)==PINS[path],'D archive')
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw['send_ns'],jt)
            np.testing.assert_array_equal(raw['joint_names'],r['joint_names'])
            require((raw['state_num'][j]==4096).all() and not raw['err_num'][j].any(),'D status')
            effort=raw['tau'][j][:,p]
    pd=drive(held(mt[sl],u[:,:,:6],jt[j],LAG),q,dq,world.limit)
    digest=real.fingerprint(jt[j],q,dq,quat,w,effort,mt[sl],u)
    return q,quat,{'effort':effort,'PD':pd},dict(start_ns=int(start),samples=len(q),max_gyro=abs(w).max(),
                max_dq=abs(dq).max(),source_sha=digest)

def evaluate(key,world,inputs,mm):
    q,quat,torques,info=inputs
    m=world.model
    d=mj.MjData(m)
    ids=wheel_ids(m,AXES)
    mu=np.maximum(m.geom_friction[ids,0],m.geom_friction[0,0])
    spread=[]
    groups={}
    for k in range(len(q)):
        d.qpos[3:7]=quat[k,[3,0,1,2]]
        d.qpos[world.qi]=q[k]
        mj.mj_forward(m,d)
        centre,edge=points(m,d,ids)
        spread.append(np.ptp(edge[:,2])*1000)
        for choice,pts in [('centre',centre),('edge',edge)]:
            J=jac(m,d,ids,pts).reshape(12,-1).T
            for name,tau in torques.items():
                rhs=d.qfrc_bias-d.qfrc_passive
                rhs[world.vi]-=tau[k]
                f=equilibrium(J,rhs)
                err=J@f-rhs
                np.testing.assert_allclose(err[:6],0.,atol=1e-8,rtol=0)
                groups.setdefault((choice,name),[]).append((err[world.vi],f.reshape(4,3)))
    result=[]
    for (choice,name),samples in groups.items():
        error,force=map(np.asarray,zip(*samples))
        z=force[:,:,2]
        friction=mu*z-np.linalg.norm(force[:,:,:2],axis=2)
        result.append(dict(clip=key,contact=choice,torque=name,offset_mm=mm,**info,
            error=real.rms(error),leg=real.rms(error[:,:12]),peak=abs(error).max(),
            spread_med=np.median(spread),spread_max=max(spread),min_normal=z.min(),
            min_margin=friction.min(),invalid_frames=(friction<0).any(1).sum(),
            rear_share=z[:,2:].sum()/z.sum()))
    return result

def rank(rows):
    index={}
    for r in rows:
        key=r['clip'],r['contact'],r['torque']
        group=index.setdefault(key,{})
        require(r['offset_mm'] not in group,'duplicate static cell')
        group[r['offset_mm']]=r
    require(len(rows)==12*len(OFFSETS) and len(index)==12,'static coverage')
    for group in index.values():
        best=best_static({k:r['error'] for k,r in group.items()})
        for k,r in group.items():
            r.update(best=(k==best),base=group[0]['error'])
