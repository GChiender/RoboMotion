"""One frozen SR9 forward solve per past observation, without integration."""
from copy import copy
from itertools import product
import numpy as np
import mujoco as mj
from s2r_endtour.motion_impulse import link
from s2r_obstruction.motion_run import placement,LAG,held,transfer,real,clearances
from s2r_coast.load_math import drive
from .contact import clipping,episode,fit,windows,check,choose

ARMS=('base','gap','rolling20','rolling40','depth','speed','solved',
      'aligned_pose','aligned','frozen_height','fr_pose','fr_frozen_height')

def grid():
    return np.asarray(list(product(range(16),repeat=2)),dtype=float)*.001

def budget(mass,p,a,rel):
    check(mass>0 and p.shape==(2,9) and a.shape==rel.shape==(9,) and
          np.isfinite(p).all() and np.isfinite([a,rel]).all(),'momentum')
    return mass*(p@(9.81+a)+np.diff(rel[::4]))

def solve_pair(p,forces,target):
    check(forces.shape==(256,9) and forces.min()>=-1.e-8 and p.shape==(2,9),'normal forces')
    impulse=forces@p.T
    idx,scores=choose(impulse,target)
    return idx,scores,impulse

def estimate(tag,w,ids,ts,imu,obs,ctrl,source):
    m=w.model
    check(m.opt.gravity[2]==-9.81 and imu.shape==(9,10) and obs.shape==(9,16,2) and
          ctrl.shape==(9,16,6) and np.isfinite(imu).all(),'inputs')
    poses=[placement(w,ids,y,g) for y,g in zip(imu,obs,strict=True)]
    heights=np.array([d.qpos[2] for d in poses])
    acc=np.array([d.xmat[1,6:]@y[:3]-9.81 for d,y in zip(poses,imu,strict=True)])
    rel=np.array([link(m,d) for d in poses])
    mass=float(m.body_subtreemass[1])
    p=windows(ts)
    target=budget(mass,p,acc,rel)
    c=grid()
    z,v=fit(ts,acc,heights,c)
    _,recent=fit(ts[-5:],acc[-5:],heights[-5:],c[:1])
    forces=np.empty_like(z)
    pd=drive(ctrl,obs[:,:,0],obs[:,:,1],w.limit)
    logs=[]
    for k,pose in enumerate(poses):
        d=copy(pose)
        d.ctrl[w.ai]=pd[k]
        for j in range(len(c)):
            d.qpos[2]=z[j,k];d.qvel[2]=v[j,k]
            d.qacc_warmstart[:]=0.
            mj.mj_forward(m,d)
            forces[j,k]=d.qfrc_constraint[2]
        check(not any(x.number for x in d.warning),'warning')
    best,scores,imp=solve_pair(p,forces,target)
    for k,t in enumerate(ts):
        logs.append(dict(**tag,source=source,k=k,stamp=t,relative_velocity=rel[k],mass=mass,
             accel_z=acc[k],origin=heights[k],z=z[best,k],vz=v[best,k],normal=forces[best,k],
             q=real.fingerprint(obs[k],ctrl[k],pd[k])))
    gridrows=[dict(**tag,source=source,trial=j,early_mm=j//16,late_mm=j%16,
             early_target=target[0],late_target=target[1],early=imp[j,0],late=imp[j,1],
             final_z=z[j,-1],final_vz=v[j,-1],error2=scores[j],chosen=int(j==best))
             for j in range(len(c))]
    report=dict(**tag,source=source,best=best,early_mm=best//16,late_mm=best%16,
         min_error2=scores[best],next_error2=np.partition(scores,1)[1],
         early_target=target[0],late_target=target[1],early=imp[best,0],late=imp[best,1],
         rolling20=recent[0,-1],rolling40=v[0,-1],height=heights[-1],z=z[best,-1],vz=v[best,-1])
    return report,logs,gridrows

def build(tag,w,ids,it,imu,jt,j,mt,u):
    seed=tag['seed']
    check(it[-1]==seed and jt[-1]<=seed and mt[-1]<=seed and len(it)>=9 and
          (j[:,:,6]==0).all(),'past')
    ii,jj,kk=clipping(it,jt,mt,seed)
    t=it[ii]
    ctrl=u[kk,np.arange(16),:6]
    check(np.array_equal(ctrl,held(mt,u[:,:,:6],t,LAG)),'MIT phase')
    reports={};hist=[];search=[];bottom={}
    for name in ['raw','aligned']:
        obs=episode(j[jj],t-jt[jj],name=='aligned')
        state,logs,trials=estimate(tag,w,ids,t,imu[ii],obs,ctrl,name)
        for n,row in enumerate(logs):
            row.update(joint=jt[jj[n]],newest=mt[kk[n].max()],oldest=mt[kk[n].min()])
        reports[name]=state
        hist.extend(logs);search.extend(trials)
        bottom[name]=placement(w,ids,imu[-1],obs[-1])
    old,_,_=transfer(w,ids,it,imu,jt,j,mt,u,seed)
    raw=reports['raw'];shift=reports['aligned']
    rec=j[-1,:,:2].copy()
    fr=[1,5,9]
    rec[fr,0]+=rec[fr,1]*((seed-jt[-1])*1.e-9)
    bottom['fr']=placement(w,ids,imu[-1],rec)
    arms={
        'base':('raw',raw['height'],0.),'gap':('raw',raw['height']+old['gap'][0],0.),
        'rolling20':('raw',raw['height'],raw['rolling20']),
        'rolling40':('raw',raw['height'],raw['rolling40']),
        'depth':('raw',raw['z'],0.),'speed':('raw',raw['height'],raw['vz']),
        'solved':('raw',raw['z'],raw['vz']),
        'aligned_pose':('aligned',shift['height'],0.),'aligned':('aligned',shift['z'],shift['vz']),
        'frozen_height':('aligned',raw['height'],0.),
        'fr_pose':('fr',bottom['fr'].qpos[2],0.),'fr_frozen_height':('fr',raw['height'],0.)}
    check(tuple(arms)==ARMS,'experiments')
    states={}
    for name,(ref,z,vz) in arms.items():
        d=copy(bottom[ref])
        d.qpos[2]=z;d.qvel[2]=vz
        mj.mj_forward(w.model,d)
        d.qacc_warmstart[:]=0.
        check(np.array_equal(d.qvel[3:],bottom['raw'].qvel[3:]) and
             np.array_equal(d.qpos[3:7],bottom['raw'].qpos[3:7]) and
             np.array_equal(d.qpos[w.qi[-4:]],bottom['raw'].qpos[w.qi[-4:]]) and
             (d.qvel[:2]==0).all() and (d.ctrl==0).all(),'initialization')
        states[name]=d
    return states, list(reports.values()),hist,search
