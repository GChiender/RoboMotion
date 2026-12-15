"""Wheel angular momentum test for the symmetric P30W nominal URDF wheels."""
from unittest.mock import patch
import numpy as np
from .drive_fit import response,previous,require,MS,TICK,NAMES
from s2r_blind.rear_geo import g,mj

def window(t,x,lo,hi):
    a,b=lo*MS,hi*MS
    query=np.r_[a,t[(t>a)&(t<b)],b]
    return np.diff(query)@((g.sample(t,x,query)[:-1]+g.sample(t,x,query)[1:])*.5)/(b-a)

def momentum(pos,vel,gyro,offset,I,arm):
    angle=pos[:,:4]-offset
    shaft=gyro[:,1:2]*np.cos(angle)+gyro[:,2:3]*np.sin(angle)
    return I*(shaft+vel[:,4:8]+vel[:,8:12]+vel[:,12:16])+arm*vel[:,12:16]

def constants(w):
    m=w.model;vi=w.vi[-4:]
    for i in vi:
        j=m.joint(m.dof_jntid[i]);body=m.body(j.bodyid[0])
        np.testing.assert_allclose(j.axis,[0.,1.,0.])
        np.testing.assert_allclose(body.ipos[[0,2]],0)
        np.testing.assert_allclose(body.inertia,[.0089754,.0047513,.0047513])
        np.testing.assert_allclose(body.iquat,[.5**.5,0.,0.,.5**.5])
    np.testing.assert_array_equal(m.dof_damping[vi],1.)
    np.testing.assert_array_equal(m.dof_frictionloss[vi],1.5)
    np.testing.assert_array_equal(m.dof_armature[vi],.018)
    return m.qpos0[w.qi[:4]],.0089754,.018

def record(w,model,lock,seed,observations,run):
    original=mj.mj_step
    vi=w.vi[-4:];ai=w.ai[-4:]
    rows=[];motor=seed.copy()
    if model in ('innovation','effort'):
        t,u,y=observations
        tap=previous(t,np.arange(400)*TICK)
        alter=(y-u if model=='innovation' else y)[tap]
    else:require(observations is None,'future inputs')
    def step(m,d):
        nonlocal motor
        k=len(rows)
        ctrl=d.ctrl[ai].copy()
        if model=='pole':
            motor=response(motor,ctrl,lock['gain'],lock['tau_ms'],.5)
            d.ctrl[ai]=motor
        if model=='innovation':d.ctrl[ai]=ctrl+alter[k]
        if model=='effort':d.ctrl[ai]=alter[k]
        require((abs(d.ctrl[ai])<=60).all(),'drive limit')
        v=d.qvel[vi].copy()
        original(m,d)
        contact=np.empty(m.nv)
        force=np.where(d.efc_type>=int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),d.efc_force,0.)
        mj.mj_mulJacTVec(m,d,contact,force)
        rest=d.qfrc_constraint[vi]-contact[vi]
        require(max(abs(rest))<=1.50001,'unexpected joint constraint')
        rows.append(np.stack([ctrl,d.qfrc_actuator[vi],contact[vi],rest,v,d.qvel[vi]]))
    with patch.object(mj,'mj_step',step):z,clip=run()
    require(len(rows)==400,'timing')
    z['balance']=np.asarray(rows)
    return z,clip

def contact_bounds(center,vmin,vmax):
    return center-(0. if vmin>.05 else 1.5),center+(0. if vmax<-.05 else 1.5)

def audit(key,z,obs,ref,par,params):
    t,u,y=obs
    # Measured timestamps include points both sides of 0 and 80 ms.
    states=ref['state'];it=ref['imu_ns'];ts=ref['state_ns']
    B=g.rotate(par[:2])
    out=[]
    dense=z['dense'];sim=z['balance']
    h=momentum(dense[:,10:26],dense[:,26:42],dense[:,7:10]@B.T,*params)
    err=np.diff(h,axis=0)/.0005-(sim[:,1]+sim[:,2]+sim[:,3]-sim[:,5])
    # 0.5 ms Euler integration changes the wheel-axis projection slightly.
    for lo,hi in [(0,50),(50,80),(80,200)]:
        clock=np.array([lo,hi])*MS
        q=g.sample(ts,states[:,:,0],clock);v=g.sample(ts,states[:,:,1],clock)
        gyro=g.sample(it,ref['imu'][:,3:6],clock)@B.T
        delta=np.diff(momentum(q,v,gyro,*params),axis=0)[0]*1000/(hi-lo)
        mean=window(ts,states[:,12:16,1],lo,hi)
        effort=window(t,y,lo,hi);ideal=window(t,u,lo,hi)
        center=delta-effort+mean
        span=slice(2*lo,2*hi)
        ctrl,act,contact,other,_,speed=sim[span].mean(axis=0)
        accel=(h[2*hi]-h[2*lo])*1000/(hi-lo)
        for i,name in enumerate(NAMES):
            sign_span=states[ts.searchsorted(clock[0])-1:ts.searchsorted(clock[1])+1,12+i,1]
            vmin,vmax=min(sign_span),max(sign_span)
            a,b=contact_bounds(center[i],vmin,vmax)
            dv=(v[1,12+i]-v[0,12+i])*1000/(hi-lo)
            bounds=[contact_bounds(delta[i]-arm*dv-scale*effort[i]+damping*mean[i],vmin,vmax)
                    for arm in (0.,.018) for scale in (.95,1.05) for damping in (0.,1.)]
            l=min(z[0]for z in bounds);r=max(z[1]for z in bounds)
            out.append(dict(**key,wheel_axis=name,start_ms=lo,end_ms=hi,
                real_v_min=vmin,real_v_max=vmax,passive_lo=a,passive_hi=b,
                passive_gap=max(0.,a-contact[i],contact[i]-b),sensitivity_lo=l,sensitivity_hi=r,
                sensitivity_gap=max(0.,l-contact[i],contact[i]-r),
                real_Hdot=delta[i],real_effort2=effort[i],real_PD=ideal[i],real_damping=-mean[i],
                real_contact_center=center[i],real_contact_lo=center[i]-1.5,real_contact_hi=center[i]+1.5,
                sim_Hdot=accel[i],sim_PD=ctrl[i],sim_effort=act[i],sim_contact=contact[i],
                sim_joint_constraint=other[i],sim_damping=-speed[i],
                sim_contact_outside=max(0.,abs(contact[i]-center[i])-1.5),
                sim_N=float(z['loads'][span,i,0].mean()),sim_closure_error=err[span,i].mean(),
                sim_closure_peak=abs(err[span,i]).max(),error_Hdot=accel[i]-delta[i],
                drive_gap=act[i]-effort[i],non_drive_gap=contact[i]+other[i]-center[i],
                damping_gap=mean[i]-speed[i]))
    require(abs(err).max()<.002,'angular momentum residual')
    return out
