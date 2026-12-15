"""Diagnostic flat-ground base displacement decomposition. Re-runs only the virtual branch."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
import mujoco as mj
from . import crouch as c,crouch_trial as t,crouch_real as r
from .crouch import need,FOOT,MS,STEP

LOWER=('FL','RL','FR','RR')


def split(base,centres,heading):
    axis=np.array([np.cos(heading),np.sin(heading)])
    x=float((base[-1]-base[0])@axis*1e3)
    u=float((centres[-1]-centres[0]).mean(axis=0)@axis*1e3)
    return x,x-u,u


def hub_series(w,ix,s):
    geom=[w.model.geom(n+'_foot_0').id for n in LOWER]
    ids=w.model.geom_bodyid[geom]
    m=w.model
    wheel=w.model.dof_jntid[w.vi[ix][FOOT]]
    d=mj.MjData(m)
    hubs=[];axles=[];omega=[]
    for row in s:
        d.qpos[:7]=row[:7]
        d.qvel[:6]=row[7:13]
        d.qpos[w.qi[ix]]=row[13:29]
        d.qvel[w.vi[ix]]=row[29:]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_comVel(m,d)
        hubs.append(d.xpos[ids]+np.einsum('bij,bj->bi',d.xmat[ids].reshape(4,3,3),m.geom_pos[geom]))
        axles.append(d.xaxis[wheel]*row[29:][FOOT,None])
        omega.append(d.cvel[ids,:3])
    return np.asarray(hubs),np.asarray(axles),np.asarray(omega)


def decompose(w,ix,state,clock,external=False):
    heading=np.radians(t.angles(state)[0])
    side=np.array([-np.sin(heading),np.cos(heading),0.])
    hubs,relative,total=hub_series(w,ix,state)
    dx,fold,hub=split(state[:,:2],hubs[:,:,:2],heading)
    def indicator(omega):
        y=(omega@side).mean(axis=1)
        return float(.108e-6*np.diff(clock)@((y[1:]+y[:-1])*.5))
    spin=indicator(relative)
    carry=indicator(total-relative)
    return dict(span_ms=float((clock[-1]-clock[0])/MS),shift_mm=None if external else dx,fold_mm=fold,
        hub_mm=None if external else hub,joint_roll_proxy_mm=spin,carrier_proxy_mm=carry,
        rolling_residual_mm=None if external else hub-spin-carry)


def single(job):
    row,scene,dest=job
    bot,ix,_,meta=t.at_rest(row,scene)
    initial=t.copy.copy(bot.data)
    old=bot.previous.copy()
    tag='_'.join(row[k] for k in ('id','model','mode','brake'))
    p=dest/'试次'/(tag+'.npz')
    seed=bot.aged[2][ix][c.LEG].copy()
    records=[]
    raw=t.integrate
    for level in (5.,0.,12.):
        bot.data=t.copy.copy(initial)
        bot.previous=old.copy()
        def run(w,order,start,end,time,arr):
            # The passive segment and all previous demand samples are left unchanged.
            arr[1:-1,FOOT,4]=level
            return raw(w,order,start,end,time,arr)
        with patch.object(t,'integrate',run):
            a,d=t.virtual(bot,ix,'sit_down',seed,.30)
        if level==5:
            with np.load(p) as archive:
                ref=archive['align_pose']
                x=a['states'][::40].astype('f4')
                need(np.array_equal(x,ref[:len(x)]),'baseline not reproduced')
        s=t.summarize(a,d)
        hit=np.flatnonzero(a['contact'][:,1:].sum(axis=1)>0)
        need(len(hit)>0,'no body contact')
        k=int(hit[0])
        take=np.unique(np.r_[np.arange(0,k,4),k])
        split_result=decompose(bot,ix,a['states'][take],a['grid'][take])
        frame=dict(id=row['id'],model=row['model'],mode=row['mode'],brake=row['brake'],wheel_kd=level,
                    **split_result,all_loaded_fraction=float((a['feet'][:k]>0).all(axis=1).mean()),
                    max_xy_mm=s['max_xy_mm'],end_mm=s['final_mm'],yaw_deg=s['final_yaw_delta_deg'],
                    peak_speed=s['wheels_rad_s'],wheel_torque=s['wheel_nm'],depth_mm=s['peak_depth_mm'],
                    first_body=s['first_body_ms'],veto=not t.check_pose(s))
        records.append(frame)
    print(tag,[(x['wheel_kd'],round(x['shift_mm'],1),round(x['fold_mm'],1),round(x['hub_mm'],1)) for x in records],flush=True)
    with (dest/'位移源'/(tag+'.json')).open('x') as f:json.dump(records,f,indent=2,allow_nan=False)
    return records


def measured(scene):
    w,_,ix=t.setup(scene,'sr9','fixed')
    results=[]
    for key,(a,phases) in c.records().items():
        b=phases[0][1]
        # Common pre-contact comparison of 5 s. Ground contact not observed on hardware.
        times=a['send_ns']
        mask=(times>=b)&(times<b+5000*MS)
        k=times[mask]
        raw=r.interp(a['raw_imu_send_ns'],a['raw_imu'],k)
        quat=raw[:,[9,6,7,8]]
        quat/=np.linalg.norm(quat,axis=1,keepdims=True)
        s=np.c_[np.zeros((len(k),3)),quat,np.zeros((len(k),3)),raw[:,3:6],a['q'][mask],a['dq'][mask]]
        diag=decompose(w,ix,s,k,True)
        results.append(dict(record=key,**diag,real_yaw_deg=r.delta_deg(quat)))
    return results


def main():
    c.offline()
    dest=Path(sys.argv[1])
    tasks=[(row,scene,dest) for row,scene in t.cases() if row['id'] in ('P01','P46') and row['mode']=='gpt' and row['brake']=='ramp']
    need(len(tasks)==4,'sensitivity matrix')
    (dest/'位移源').mkdir()
    with ProcessPoolExecutor(4) as executor:results=list(executor.map(single,tasks))
    with (dest/'位移源/实录几何.json').open('x') as f:json.dump(measured(tasks[0][1]),f,indent=2,allow_nan=False)


if __name__=='__main__':main()
