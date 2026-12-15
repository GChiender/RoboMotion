"""Single initial condition from past packets, then autonomous physics under logged MIT."""
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np
from s2r import yaw
from s2r_passage.ground_raw import source,baseline,NAMES,MS,sha,require,PINS,BASE,D
from s2r_jointloop import phase
from s2r.native import record
from s2r_passage.ground_math import span
from s2r_contact import policy_clock

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_sweep/seeded'
SOURCE=HERE.parent/'main/驱动'
REFERENCES={
 'CL2':'e76837ccdacc618b962faf8daba3a733edb1df5ea997fe0c007369ce8b3e975c',
 'CL3':'9a7048b764b651fd7d9cdaa90ee7c613a6c083d73ecea28b4c8e1c197ab974a2',
 'CR1':'db8643f88a3b2f692f7c62c1188fc5feb5ef6c611a7cac23ec9d502087194db4',
 'CR2':'0a11b6eff509d8019a99db179597599a7643c9f7871a9f983b4c8b4cd12bfcc2',
 'D1':'4a88e310eb348a9b66a45868c8ee4891a8cc00146375d1a2ea85dfff65f1e88f',
 'D2':'7e0ad3a67a25d007f73e37c32de3523167e1bdab4bff0406052126332eb0c272'}
ARMS=('warm','height','joints','tilt','body')
STEP=500000


def past(t,a,age):
    j=int(np.searchsorted(t,a,'right'))-1
    if j<0 or not 0<=a-t[j]<=age:raise ValueError('missing last input')
    return j


def tilt(q,y):
    """Real xyzw to MuJoCo wxyz. Replace yaw by y without changing body gravity."""
    x1=np.array(q,dtype=float)
    if not abs(np.linalg.norm(x1)-1)<.01:raise ValueError('quaternion')
    x,y0,z,w=x1/np.linalg.norm(x1)
    angle=(y-np.arctan2(2*(w*z+x*y0),1-2*(y0*y0+z*z)))/2
    c,s=np.cos(angle),np.sin(angle)
    return np.array([c*w-s*z,c*x-s*y0,c*y0+s*x,c*z+s*w])


def targets(t,mt,u,delay):
    delay=np.asarray(delay)
    if (np.any(delay<0) or delay.dtype.kind!='i' or len(delay)!=u.shape[1]
        or np.any(np.diff(mt)<=0) or np.any(np.diff(t)!=STEP)):
        raise ValueError('drive')
    result=np.empty((len(t),u.shape[1],6))
    for j,d in enumerate(delay):
        query=t-d*STEP
        span(mt,query[0],query[-1],4*MS)
        result[:,j]=u[mt.searchsorted(query,'right')-1,j,:6]
    if not np.isfinite(result).all():raise ValueError('MIT')
    return result


def limits(x):
    def first(limit):
        ix=np.flatnonzero(np.asarray(x)>limit)
        return float(ix[0]*.0005) if len(ix) else None
    return first(5.),first(45.)


def support(kind,size,z):
    if kind==6:return np.abs(z)@size
    if kind==5:return np.linalg.norm(z[:2])*size[0]+abs(z[2])*size[1]
    raise ValueError('unexpected geometry')


def clearance(m,d,axis):
    scratch=mj.MjData(m)
    scratch.qpos[:]=d.qpos
    mj.mj_fwdPosition(m,scratch)
    heights=np.full(m.ngeom,np.inf)
    require(m.geom(0).name=='floor' and m.geom_pos[0,2]==0.,'floor')
    for j in range(1,m.ngeom):
        heights[j]=scratch.geom_xpos[j,2]-support(m.geom_type[j],m.geom_size[j],scratch.geom_xmat[j,6:9])
    ids=[m.geom(n[:2]+'_foot_0').id for n in axis[-4:]]
    gaps=heights[ids]
    require(gaps.min()==heights.min(),'unexpected support')
    return gaps


def direction(q):
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    x,y,z,w=q.T
    return np.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),axis=-1)


def inclination(real,sim):
    return np.rad2deg(np.arccos(np.clip(np.sum(direction(real)*direction(sim),axis=-1),-1.,1.)))


def init(actor,axis,seed,arm,first):
    q,v,imu=seed
    w=actor.world
    m,d=w.model,w.data
    z0=d.qpos[2]
    if arm in ('joints','tilt','body'):
        d.qpos[w.qi[:12]]=q[:12]
        d.qvel[w.vi]=v
    if arm in ('tilt','body'):
        y=yaw(d.qpos[[4,5,6,3]][None])[0]
        d.qpos[3:7]=tilt(imu[6:10],y)
    if arm=='body':d.qvel[3:6]=imu[3:6]
    before=clearance(m,d,axis)
    if arm!='warm':
        d.qpos[2]-=before.min()
        d.qacc_warmstart[:]=0.
        mj.mj_forward(m,d)
    gaps=clearance(m,d,axis)
    require(arm=='warm' or abs(gaps.min())<1e-9,'support height')
    s=record(actor)
    def tau(p,r):return first[:,2]+first[:,3]*(first[:,0]-p)+first[:,4]*(first[:,1]-r)
    ref=tau(q,v)
    applied=tau(s[10:26],s[26:42])
    return dict(z_m=s[2],lift_mm=(s[2]-z0)*1000,uncorrected_min_mm=before.min()*1000,
                **{n[:2]+'_gap_mm':g*1000 for n,g in zip(axis[-4:],gaps,strict=True)},
                q_err_rad=max(abs(q[:12]-s[10:22])),dq_err_rad_s=max(abs(v-s[26:42])),
                omega_err_rad_s=max(abs(imu[3:6]-s[7:10])),gravity_err_deg=inclination(imu[6:10],s[[4,5,6,3]]),
                tau_diff_nm=max(abs(applied-ref)))


def integrate(actor,commands):
    """Independent torque calculation; no logged IMU or state argument."""
    w=actor.world
    d,m=w.data,w.model
    n=len(commands)
    start=d.time
    axis=w.qi
    velocity=w.vi
    ai=np.array(w.ai)
    rows=[]
    xy=np.empty((n,2))
    depth=np.empty(n)
    height=np.empty(n)
    bound=np.minimum(commands[:,:,5],w.limit)
    for i,mit in enumerate(commands):
        if i%40==0:rows.append(record(actor))
        xy[i]=d.qpos[4:6]
        height[i]=d.qpos[2]
        q,dq,ff,kp,kd,_=mit.T
        u=ff+kp*(q-d.qpos[axis])+kd*(dq-d.qvel[velocity])
        d.ctrl[ai]=np.clip(u,-bound[i],bound[i])
        mj.mj_step(m,d)
        depth[i]=-d.contact.dist.min(initial=0.)
    states=np.array(rows)
    angles=np.degrees(np.arccos(np.clip(1-2*np.sum(xy**2,axis=1),-1.,1.)))
    require(np.isfinite(states).all() and np.isfinite(angles).all() and
            not any(warn.number for warn in d.warning) and abs(d.time-start-n*.0005)<1e-8,'integration')
    return states,angles,depth,height


def metrics(raw,tt,states,axis,edges,first5,first45,meta):
    t=raw['send_ns']
    it=raw['raw_imu_send_ns']
    span(t,tt[0],tt[-1],4*MS)
    span(it,tt[0],tt[-1],10*MS)
    imu=raw['raw_imu'][it.searchsorted(tt,'right')-1]
    measured=raw['pose'][t.searchsorted(tt,'right')-1]
    x=phase.project(states,[list(axis).index(n) for n in NAMES])
    errors=np.column_stack([x-measured,states[:,7:10]-imu[:,3:6]])
    delta=inclination(imu[:,6:10],states[:,[4,5,6,3]])
    headings=np.degrees(yaw(states[:,[4,5,6,3]])-yaw(imu[:,6:10]))
    sec=(tt-tt[0])/1e9
    windows=[('stand',0,.2),('early',.2,1.),('middle',1.,2.),('late',2.,4.),
             ('all',0.,sec[-1]+.02),('before5',0.,first5 if first5 is not None else sec[-1]+.02)]
    windows.extend(('move'+str(k+1),(a-tt[0])/1e9,(b-tt[0])/1e9) for k,(a,b) in enumerate(edges))
    result=[]
    for label,a,b in windows:
        use=(sec>=a)&(sec<b)
        if not use.any():continue
        idx=np.flatnonzero(use)
        each=np.sqrt(np.mean(errors[use]**2,axis=0))
        y=headings[use]-headings[idx[0]]
        result.append(dict(**meta,period=label,n=len(idx),from_s=a,to_s=b,
              includes45=int(first45 is not None and sec[idx[-1]]>=first45),
              tilt_rmse_deg=np.sqrt(np.mean(delta[use]**2)),yaw_rmse_deg=np.sqrt(np.mean(y**2)),
              leg_max_rad=max(each[phase.LEGS]),wheel_max_rad_s=max(each[phase.WHEELS]),
              gyro_max_rad_s=max(each[16:]),**dict(zip([*NAMES,'wx','wy','wz'],each,strict=True))))
    return result


def study(job):
    out,key=job
    phase.WORK=policy_clock.WORK=HERE
    raw=source('D' if key.startswith('D') else key)
    z=baseline(key,raw)
    src=SOURCE/(key+'_real.npz')
    require(sha(src)==REFERENCES[key],'reference trace')
    with np.load(src) as f:old=dict(f)
    t=old['board']
    start=t[0]
    require(np.all(np.diff(t)==STEP*40),'state cadence')
    axis=list(old['order'])
    require(axis==list(z['axis_names']) and all(v.endswith('_foot_joint') for v in axis[-4:]),'order')
    order=[list(raw['joint_names']).index(n) for n in axis]
    p=past(raw['send_ns'],start,4*MS)
    h=past(raw['raw_imu_send_ns'],start,10*MS)
    seed=(raw['q'][p,order],raw['dq'][p,order],raw['raw_imu'][h])
    clock=start+np.arange(len(t)*40)*STEP
    mt=raw['raw_target_send_ns']
    commands=targets(clock,mt,raw['raw_target'][:,order,:],old['delay_ticks'])
    require(not np.any(commands[:,-4:,3]),'wheel angle would affect PD')
    ix=old['edge_ns'].searchsorted(clock,'right')-1
    np.testing.assert_array_equal(commands,old['targets'][ix])
    # Only a deterministic standing warm-up is used. No future recorded commands in initialization.
    zero=dict(cmd_board_ns=np.arange(start-3500*MS,t[-1]+30*MS,20*MS))
    zero['cmd']=np.zeros((len(zero['cmd_board_ns']),3))
    docs=[]
    errors=[]
    for arm in ARMS:
        actor=phase.independent(zero,t,1450,z['params'])
        require(list(actor.actor.driver.walk.names)==axis and actor.world.model.opt.timestep==.0005 and
                np.array_equal(actor.delay[:,0],old['delay_ticks']),'model')
        np.testing.assert_array_equal(record(actor),old['states'][0])
        initial=init(actor,axis,seed,arm,commands[0])
        state,angle,depth,height=integrate(actor,commands)
        if arm=='warm':np.testing.assert_array_equal(state,old['states'])
        first5,first45=limits(angle)
        file=out/f'{key}_{arm}.npz'
        with file.open('xb') as f:
            np.savez_compressed(f,states=state,board=t,order=axis,dt_ns=STEP,
                tilt_deg=angle,depth_m=depth,z_m=height,
                seed_leg_q=seed[0][:12],seed_dq=seed[1],seed_imu=seed[2])
        meta=dict(series=key,arm=arm)
        docs.append(dict(**meta,start_ns=start,joint_age_ms=(start-raw['send_ns'][p])/MS,
              imu_age_ms=(start-raw['raw_imu_send_ns'][h])/MS,**initial,
              first5_s=first5,first45_s=first45,peak_deg=angle.max(),min_z_m=height.min(),
              initial_depth_mm=depth[0]*1000,depth_first200_mm=depth[:400].max()*1000,
              depth_max_mm=depth.max()*1000,trace=sha(file),
              command_sha256=hashlib.sha256(np.ascontiguousarray(commands)).hexdigest()))
        errors.extend(metrics(raw,t,state,axis,z['edges'],first5,first45,meta))
        print(key,arm,first5,first45,round(angle.max(),3),flush=True)
    return docs,errors


def run(out):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(study,[(out,k) for k in REFERENCES]))
    for i,name in enumerate(('初态','逐段')):
        rows=[row for result in data for row in result[i]]
        with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    receipt=dict(inputs={str(k.relative_to(BASE)):v for k,v in PINS.items()},source=REFERENCES,
          plan=sha(HERE/'plan.md'),script=sha(Path(__file__)),mujoco=mj.__version__,numpy=np.__version__,
          arms=ARMS,n=len(data)*len(ARMS),states=sum(len(np.load(out/(k+'_warm.npz'))['board']) for k in REFERENCES))
    (out/'回执.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
