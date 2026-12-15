"""Time aligned native IMU, state and effort comparisons; unobserved translation stays unlabelled."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import crouch as c,crouch_trial as t
from .crouch import need,MS,LEG,FOOT,STEP


def interp(grid,s,when):
    need(np.diff(grid).min()>0 and grid[0]<=min(when)<=max(when)<=grid[-1],'outside trace')
    k=np.searchsorted(grid,when).clip(1,len(grid)-1)
    f=(when-grid[k-1])/(grid[k]-grid[k-1])
    return s[k-1]*(1.-f[:,None])+s[k]*f[:,None]


def rms(x):
    return np.sqrt(np.mean(x*x,axis=0))


def delta_deg(quat):
    headings=t.angles(np.c_[np.zeros((len(quat),3)),quat])
    return float(headings[-1]-headings[0])


def wheel(clock,v):
    # Signed joint angular travel times the URDF wheel radius; not base travel.
    return (np.diff(clock).astype(float)@((v[1:]+v[:-1])*.5)*.108e-6).tolist()


def metrics(key,stage,left,right,w,trace,store):
    state,grid=trace['states'],trace['grid']
    state_ns=w['send_ns']
    imu_ns=w['raw_imu_send_ns']
    h=(state_ns>=left)&(state_ns<right)
    g=(imu_ns>=left)&(imu_ns<right)
    tk=state_ns[h];tu=imu_ns[g]
    s=interp(grid,state,tk)
    b=interp(grid,state,tu)
    raw=w['raw_imu'][g]
    imu=raw[:,[9,6,7,8]]
    grav=np.degrees(np.arccos(np.clip((t.up(b[:,3:7])*t.up(imu)).sum(axis=1),-1,1)))
    legs=rms(s[:,13:29][:,LEG]-w['q'][h][:,LEG])
    wheelvel=rms(s[:,29:][:,FOOT]-w['dq'][h][:,FOOT])
    gyro=rms(b[:,10:13]-raw[:,3:6])
    rr=rms(grav)
    tau=np.clip(trace['tau'][grid.searchsorted(tk,'right')-1],-np.where(LEG,150,60),np.where(LEG,150,60))
    load=(grid[:-1]>=left)&(grid[:-1]<right)
    measured_wheel=wheel(tk,w['dq'][h][:,FOOT])
    sim_wheel=wheel(tk,s[:,29:][:,FOOT])
    body=(grid[:-1]>=left)&(trace['contact'][:,2]>0)
    hit=bool((body&load).any())
    first_body=(int(grid[:-1][body&load][0])-left)/MS if hit else None
    drive=rms(w['tau'][h]-tau)
    store[stage+'_time_ms']=(tu-left)/MS
    store[stage+'_real_imu_q']=imu.astype('f4')
    store[stage+'_sim_imu_q']=b[:,3:7].astype('f4')
    store[stage+'_real_gyro']=raw[:,3:6].astype('f4')
    store[stage+'_sim_gyro']=b[:,10:13].astype('f4')
    store[stage+'_joint_time_ms']=(tk-left)/MS
    store[stage+'_wheel_dq']=np.c_[w['dq'][h][:,FOOT],s[:,29:][:,FOOT]].astype('f4')
    return dict(case=key,phase=stage,samples=int(h.sum()),imus=int(g.sum()),
       worst_leg_rad=float(legs.max()),worst_wheel_rad_s=float(wheelvel.max()),worst_gyro_rad_s=float(gyro.max()),
       gravity_deg=float(rr),gravity_max_deg=float(grav.max()),peak_torque_error_nm=float(drive.max()),
       leg_rad=legs.tolist(),wheel_rad_s=wheelvel.tolist(),gyro_rad_s=gyro.tolist(),effort_rmse_nm=drive.tolist(),
       physical_pass=t.gate(legs,wheelvel,gyro,rr,grav.max()),
       real_yaw_deg=delta_deg(imu),sim_yaw_deg=delta_deg(b[:,3:7]),
       real_gyro_z_deg=float(np.rad2deg(np.diff(tu)*1e-9@((raw[1:,5]+raw[:-1,5])/2))),
       sim_gyro_z_deg=float(np.rad2deg(np.diff(tu)*1e-9@((b[1:,12]+b[:-1,12])/2))),
       real_wheel_mm=measured_wheel,sim_wheel_mm=sim_wheel,
       sim_xy_mm=float(np.linalg.norm(s[-1,:2]-s[0,:2])*1000),
       sim_initial_z=float(s[0,2]),sim_end_z=float(s[-1,2]),sim_first_body_ms=first_body,
       sim_peak_force_N=float(trace['contact'][load].sum(axis=1).max()),
       clip_steps=int(trace['clip'][load].any(axis=1).sum()))


def run(job):
    dest,key,model=job
    scene=c.json.loads(c.MAP.read_bytes())['P01']
    w,spans=c.records()[key]
    obs,hist,proof=c.stand.prepare(w,spans)
    start=spans[0][1]
    bot,ix,t0=t.init_replay(scene,model,w,hist[0]+40*MS)
    need(t0==hist[0],'causal replay')
    a=t.integrate(bot,ix,t0,spans[-1][-1],w['raw_target_send_ns'],w['raw_target'][:,:,:6])
    storage=dict(labels=t.TRAJECTORY,groups=t.GROUP,anchor=start,origin=t0)
    t.compact(a,'sim',storage)
    result=[dict(model=model,**metrics(key,*part,w,a,storage)) for part in spans]
    case=key+'_'+model
    print(case,[(p['phase'],p['physical_pass'],round(p['sim_xy_mm'],2)) for p in result],flush=True)
    if dest:
        with (dest/(case+'.npz')).open('xb') as f:np.savez_compressed(f,**storage)
        with (dest/(case+'.json')).open('x') as f:json.dump(dict(proof=proof,results=result),f,allow_nan=False)
    return result


def main():
    c.offline()
    dest=Path(sys.argv[1])/'实录核对'
    dest.mkdir()
    with ProcessPoolExecutor(4) as executor:
        rows=list(executor.map(run,[(dest,k,m) for m in ('sr9','fit1') for k in c.REAL_IDS]))
    need(len(rows)==8,'matrix')


if __name__=='__main__':main()
