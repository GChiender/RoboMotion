"""Recover ground reactions at MuJoCo's pre-integration state in the frozen D7 test."""
from unittest.mock import patch
from pathlib import Path
import numpy as np
import mujoco as mj

from s2r_gapstudy.isolate_run import seed, AXES, real, require, sha, MS, STEP, replay, roll, sample
from s2r_pivot.grip_stream import verify_model
from s2r_crossdepth.phase_hub import rotations
from .contact import torques

PREVIOUS=real.ROOT/'unit_tests/task_p30w_s2r_gapstudy/isolate'
PIN='2304745a8348d9c46eee63e754e20ab0a6b177cb3cce5e9e1170c583046bb6a8'
CASES=('native','both','legs','wheels','mu60','mu80')
LEGS=('FL','FR','RL','RR')

def source():
    digest=PREVIOUS/'SHA256SUMS'
    require(sha(digest)==PIN,'previous study')
    for line in digest.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(real.ROOT/p)==h,p)
    return seed()

def collect(state,u,mu):
    """Use the same engine and PD controller. Check contact wrench against the free joint."""
    w=state['world']
    m=w.model
    ids=verify_model(m,AXES)
    main=m.body('base_link').id
    require(m.opt.integrator==0 and m.opt.timestep==STEP*1.e-9 and m.npair==0
        and (m.geom_friction[ids,0]==.7).all() and m.geom_friction[0,0]==.5
        and not m.geom_priority[ids].any() and m.opt.cone==1,'contact law')
    n=len(u)
    lookup=np.full(m.ngeom,4)
    lookup[ids]=np.arange(4)
    pose=np.empty((n,3,3))
    centre=np.empty((n,3))
    target=np.empty((n,6))
    edge=np.empty((n,4))
    points=[];forces=[];stamp=[];speed=[]
    advance=mj.mj_step
    pos=np.empty((n,3))
    v=np.empty((n,m.nv))
    f=np.empty(6);J=np.empty((3,m.nv))
    calls=0
    def observe(model,d):
        nonlocal calls
        i=calls
        calls+=1
        pos[i]=d.qpos[:3]
        v[i]=d.qvel
        advance(model,d)
        pose[i]=d.xmat[main].reshape(3,3)
        centre[i]=d.subtree_com[0]
        target[i]=d.qfrc_constraint[:6]
        az=d.geom_xmat[ids,8]
        edge[i]=d.geom_xpos[ids,2]-np.sqrt(np.maximum(0.,1-az*az))*m.geom_size[ids,0]-np.abs(az)*m.geom_size[ids,1]
        for cno,c in enumerate(d.contact):
            low,g=c.geom
            require(low==0 and c.dim==3,'non-plane contact')
            if c.efc_address<0:continue
            if lookup[g]<4:require(c.friction[0]==mu,'friction')
            mj.mj_contactForce(m,d,cno,f)
            mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[g])
            stamp.append((i,g))
            speed.append(J[:2]@v[i])
            points.append(c.pos.copy())
            forces.append(f[:3]@c.frame.reshape(3,3))
    m.geom_friction[ids,0]=mu
    try:
        with patch.object(mj,'mj_step',observe):
            x,_=replay(w,state[0],u)
    finally:
        m.geom_friction[ids,0]=.7
    require(calls==n,'steps')
    np.testing.assert_allclose(pose,rotations(x[:,3:7]),atol=1e-12,rtol=0)
    np.testing.assert_array_equal(x[:,:3],pos)
    points,forces,speed=map(np.asarray,(points,forces,speed))
    ix,g=np.asarray(stamp).T
    foot=lookup[g]
    require(np.min(forces[:,2])>=0 and np.isfinite(speed).all(),'load')
    load=np.zeros((n,5))
    energy=np.zeros_like(load)
    shear=np.zeros_like(load)
    np.add.at(load,(ix,foot),forces[:,2])
    np.add.at(energy,(ix,foot),forces[:,2]*np.sum(speed**2,axis=1))
    np.add.at(shear,(ix,foot),np.linalg.norm(forces[:,:2],axis=1))
    net=np.zeros((n,3))
    np.add.at(net,ix,forces)
    normal=np.zeros_like(net)
    horizontal=np.zeros_like(net)
    lever=points-centre[ix]
    vert=forces.copy()
    vert[:,:2]=0.
    np.add.at(normal,ix,np.cross(lever,vert))
    np.add.at(horizontal,ix,np.cross(lever,forces-vert))
    for k in range(0,n,211):
        sl=slice(*ix.searchsorted([k,k+1]))
        np.testing.assert_allclose(torques(points[sl],forces[sl],centre[k]),
                                  [normal[k],horizontal[k]],atol=1e-10,rtol=0)
    predicted=normal+horizontal+np.cross(centre-pos,net)
    measured=np.einsum('tij,tj->ti',pose,target[:,3:])
    err_force=np.max(np.abs(target[:,:3]-net))
    err_torque=np.max(np.abs(measured-predicted))
    require(max(err_force,err_torque)<1.e-8,('wrench',err_force,err_torque))
    # Yaw-aligned horizontal axes; no pitch/roll compensation in vertical.
    heading=pose[:,:2,0]
    forward=heading/np.linalg.norm(heading,axis=1)[:,None]
    left=np.c_[-forward[:,1],forward[:,0]]
    def level(z):
        return np.stack([(z[:,:2]*ax).sum(1) for ax in (forward,left)],axis=1)
    bad=np.flatnonzero((foot==4)&(forces[:,2]>1))
    other=m.geom(g[bad[0]]).name if len(bad) else ''
    return dict(state=x,load=load[:,:4],energy=energy[:,:4],shear=shear[:,:4],other=load[:,4],impact=other,
          edge=edge,centre=centre,normal=level(normal),horizontal=level(horizontal),
          force_error=err_force,moment_error=err_torque,contacts=len(ix))

def profile(data,case):
    r,a,p,grid,state,ctrl,recorded,history,ref,on=data
    u=ctrl.copy()
    if case in ('legs','both','mu60','mu80'):u[:,:12]=recorded[:,:12]
    if case in ('wheels','both','mu60','mu80'):u[:,12:]=recorded[:,12:]
    mu={'mu60':.6,'mu80':.8}.get(case,.7)
    trace=collect(state,u,mu)
    trace['mu']=mu
    x=trace['state']
    pin=ref.get(case,ref['both'])
    require(real.fingerprint(u)==pin['control_sha'],'controls')
    if case in ref:require(real.fingerprint(x)==pin['state_sha'],'state')
    if case=='native':np.testing.assert_array_equal(x,history)
    it=r['raw_imu_send_ns']
    sl=slice(*it.searchsorted([grid[0],grid[-1]]))
    t=it[sl]
    require(len(t)==800 and np.max(np.diff(t))<=10*MS,'IMU')
    obs=r['raw_imu'][sl]
    v=sample(grid,x,t,STEP)
    tilt=roll.score.old.inclination(obs[:,6:10],v[:,[4,5,6,3]])
    trace.update(tilt=tilt,imu_ns=t,tilt_ms=(t-grid[0])/MS,control=pin['control_sha'])
    return trace
