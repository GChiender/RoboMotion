"""Causal initial conditions followed by open-loop MIT replays. Offline only."""
from pathlib import Path
import sys, json, csv
import mujoco as mj
import numpy as np
from s2r_gapstudy.motion_run import (split,base,real,phases,predict,require,raw,
        sha,STEP,LAG,held,replay,sample)
from s2r_coast.load_contact import wheel_ids,points,jac
from s2r_sweep.seeded import tilt,clearance,inclination
from s2r import yaw
from .short import VARIANTS,HORIZONS,MS,coverage,counter,inverse,axis_rmse,confirm,multiply

PARENT=real.ROOT/'unit_tests/task_p30w_s2r_gapstudy/motion'
PIN='7e8578787b20f95d3131482f4170fa45da89ae3ff6c1af6f7115627e902a101e'

def inputs():
    require(sha(PARENT/'SHA256SUMS')==PIN and sha(raw.URDF)==raw.SHA,'sources')
    for line in (PARENT/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(sha(real.ROOT/name)==h,name)
    key,r,a,parts=split(None)
    z,state,seed=predict(key,r,a,{0})
    old=json.loads((PARENT/'正式/来源.json').read_text())
    start=int(a['t'][0])
    require(seed==old['seed_ns']<start and real.fingerprint(z['history'])==old['states'] and
            real.fingerprint(z['mit'])==old['policy'] and LAG.tolist()==old['lag_ns'] and
            STEP==old['step_ns'] and start==old['start_ns'],'SR9')
    p=base.order(r['joint_names'],a['names'])
    t=r['raw_target_send_ns']
    schedule=[('D1','quiet'+str(i),start-i*1000*MS) for i in (30,26,22,18)]
    schedule.append(('D1','origin',start))
    for clip,stage,k in phases(t,r['raw_target'][:,p,:6],parts):
        schedule.append((clip,stage,int(t[k])))
        if stage!='brake':schedule.append((clip,stage+'200',int(t[k])+200*MS))
    require(len(schedule)==len({on for _,_,on in schedule})==25,'schedule')
    return r,a,p,schedule,state,old

def prepare(r,on,p):
    stop=on+HORIZONS[-1]*MS
    jt,it,mt=(r[v] for v in ('send_ns','raw_imu_send_ns','raw_target_send_ns'))
    j=coverage(jt,on,stop,4*MS)
    h=coverage(it,on,stop,10*MS)
    k=coverage(mt,on-max(LAG),stop,4*MS)
    k=slice(k.start-1,k.stop)
    controls=r['raw_target'][k][:,p]
    require(counter(controls) and not controls[:,12:,3].any(),'counter or wheel stiffness')
    q=r['q'][j.start-1,p]
    v=r['dq'][j.start-1,p]
    imu=r['raw_imu'][h.start-1]
    obs=np.c_[r['q'][j][:,p[:12]],r['dq'][j][:,p[12:]]]
    inertial=r['raw_imu'][h]
    clock=np.arange(on,stop,STEP,dtype=np.int64)
    tape=held(mt[k],controls[:,:,:6],clock,LAG)
    pins=dict(origin_ns=on,joint_ns=jt[j.start-1],imu_ns=it[h.start-1],mit_first_ns=mt[k.start],
        mit_last_ns=mt[k.stop-1],mit_count=len(controls),joint_n=len(obs),imu_n=len(inertial),
        joint_ms=(on-jt[j.start-1])/MS,imu_ms=(on-it[h.start-1])/MS,
        seed_sha=real.fingerprint(q,v,imu),observation_sha=real.fingerprint(jt[j],obs,it[h],inertial),
        publication_sha=real.fingerprint(mt[k],controls),applied_sha=real.fingerprint(tape))
    return (q,v,imu),clock,tape,(jt[j],obs,it[h],inertial),pins

def initial(world,axes,q,v,imu,variant):
    m=world.model
    d=mj.MjData(m)
    d.qpos[:2]=0.
    d.qpos[3:7]=tilt(imu[6:],0.)
    d.qpos[world.qi]=q
    d.qvel[world.vi]=v
    d.qvel[:3]=0.
    d.qvel[3:6]=imu[3:6]
    d.qpos[2]-=min(clearance(m,d,axes))
    mj.mj_forward(m,d)
    g=clearance(m,d,axes)
    ids=wheel_ids(m,axes)
    _,edge=points(m,d,ids)
    np.testing.assert_allclose(g,edge[:,2],atol=1e-10,rtol=0)
    velocities=jac(m,d,ids,edge)@d.qvel
    d.qvel[:3]=inverse(velocities,g,variant)
    d.qacc_warmstart[:]=0.
    mj.mj_forward(m,d)
    np.testing.assert_array_equal(d.qpos[world.qi],q)
    np.testing.assert_array_equal(d.qvel[world.vi],v)
    require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'seed')
    props=dict(z=d.qpos[2],vx=d.qvel[0],vy=d.qvel[1],vz=d.qvel[2],near_count=int((g<=.003).sum()),
        **{'gap_'+k+'_mm':float(x*1000) for k,x in zip(('FL','FR','RL','RR'),g,strict=True)})
    return d,props

def yaw_relative(q,first):
    angles=np.unwrap(yaw(np.vstack([first,q])))
    return np.degrees(angles[1:]-angles[0])

def evaluate(meta,clock,x,truth,q0,axes):
    jt,obs,it,imu=truth
    m=sample(clock,x,it,STEP)
    a=sample(clock,x,jt,STEP)
    joint=np.c_[a[:,10:22],a[:,38:]]-obs
    sim=m[:,[4,5,6,3]]
    incl=inclination(imu[:,6:10],sim)
    heading=yaw_relative(sim,x[0,[4,5,6,3]])-yaw_relative(imu[:,6:10],q0)
    gyro=m[:,7:10]-imu[:,3:6]
    st=(jt-clock[0])/MS
    si=(it-clock[0])/MS
    events=dict(**meta)
    for level in (1,3,15):
        hit=np.flatnonzero(incl>level)
        i=confirm(incl,level)
        events['first%d_ms'%level]=si[hit[0]] if len(hit) else None
        events['confirm%d_ms'%level]=si[i] if i is not None else None
    windows=[];each=[];ever=True
    for index,h in enumerate(HORIZONS):
        for kind,lo in [('prefix',0),('bin',0 if not index else HORIZONS[index-1])]:
            j=(st>=lo)&(st<h)
            i=(si>=lo)&(si<h)
            require(j.any() and i.any(),'bin')
            errors=axis_rmse(joint[j])
            leg,wheel=errors[:12],errors[12:]
            rates=np.sqrt((gyro[i]**2).mean(axis=0))
            rms=real.rms(incl[i])
            peak=max(incl[i])
            passed=max(leg)<=.02 and max(wheel)<=.15 and max(rates)<=.05 and rms<=1 and peak<=3
            if kind=='prefix':ever=ever and passed
            windows.append(dict(**meta,window=kind,left_ms=lo,right_ms=h,joints=int(j.sum()),imu=int(i.sum()),
                leg=real.rms(leg),wheel=real.rms(wheel),worst_leg=max(leg),worst_wheel=max(wheel),
                leg_axis=axes[int(np.argmax(leg))],wheel_axis=axes[12+int(np.argmax(wheel))],
                gx=rates[0],gy=rates[1],gz=rates[2],tilt_deg=rms,peak_deg=peak,yaw_deg=real.rms(heading[i]),
                matched=int(passed),through=int(ever) if kind=='prefix' else None))
            if kind=='prefix':
                each.extend(dict(**meta,ms=h,axis=name,unit='rad' if l<12 else 'rad/s',
                    rmse=errors[l],peak=max(abs(joint[j,l]))) for l,name in enumerate(axes))
    return events,windows,each

def save(dest,name,items):
    with (dest/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)

def mount(world,r,p,a):
    begin=int(a['t'][0])-40_000*MS
    stop=begin+500*MS
    j=coverage(r['send_ns'],begin,stop,4*MS)
    i=coverage(r['raw_imu_send_ns'],begin,stop,10*MS)
    q=r['q'][j][:,p]
    v=r['dq'][j][:,p]
    imu=r['raw_imu'][i]
    require(np.max(np.abs(v))<.02 and np.max(np.abs(imu[:,3:6]))<.02,'static required')
    z=imu.mean(axis=0)
    def rotation(x):
        y=np.r_[x,0.]
        length=np.linalg.norm(y)
        return np.r_[y*.5*np.sinc(length/(2*np.pi)),np.cos(length/2)]
    def residual(x):
        obs=z.copy()
        obs[6:]=multiply(z[6:],rotation(x))
        d,_=initial(world,a['names'],q.mean(axis=0),np.zeros(16),obs,'zero')
        gaps=clearance(world.model,d,a['names'])
        return gaps-gaps.mean()
    x=np.zeros(2)
    before=residual(x)
    for _ in range(8):
        b=residual(x)
        jacobian=np.column_stack([(residual(x+t)-b)/1e-6 for t in np.eye(2)*1e-6])
        correction=np.linalg.lstsq(jacobian,-b,rcond=None)[0]
        x=x+correction
    require(np.linalg.norm(correction)<1e-6 and np.linalg.norm(x)<.1,'fit')
    delta=rotation(x)
    matrix=np.empty(9)
    mj.mju_quat2Mat(matrix,delta[[3,0,1,2]])
    return delta,matrix.reshape(3,3),dict(start=begin,stop=stop,n_imu=len(imu),n_state=len(q),
        data=real.fingerprint(q,v,imu),rotation_deg=np.degrees(x).tolist(),xyzw=delta.tolist(),
        before_mm=(before*1000).tolist(),after_mm=(residual(x)*1000).tolist())

def launch(dest):
    r,a,p,schedule,state,old=inputs()
    runs=[];metrics=[];each=[]
    delta,matrix,fit=mount(state["world"],r,p,a)
    for clip,phase,on in schedule:
        init,clock,tape,truth,pins=prepare(r,on,p)
        q,v,imu=init
        group='control' if phase.startswith('quiet') else 'original' if phase=='origin' else 'motion'
        if group=='control':
            require(np.max(np.abs(truth[1][:,12:]))<.01 and np.max(np.abs(truth[3][:,3:6]))<.02,'quiet reference')
        for variant in (*VARIANTS,'mount'):
            tag=dict(group=group,clip=clip,phase=phase,variant=variant)
            if variant=='hold':
                x=np.broadcast_to(fixed,(len(clock),42))
                props=dict.fromkeys(props)
                torque=None
            else:
                obs=imu.copy()
                if variant=='mount':
                    obs[6:]=multiply(imu[6:],delta)
                    obs[3:6]=matrix.T@imu[3:6]
                seed,props=initial(state['world'],a['names'],q,v,obs,'zero' if variant=='mount' else variant)
                x,tau=replay(state['world'],seed,tape)
                fixed=x[0].copy()
                torque=real.fingerprint(tau)
                np.testing.assert_array_equal(x[0,10:26],q)
                np.testing.assert_array_equal(x[0,26:],v)
            pred=x
            if variant=='mount':
                pred=x.copy()
                pred[:,[4,5,6,3]]=multiply(x[:,[4,5,6,3]],delta*[-1,-1,-1,1])
                pred[:,7:10]=x[:,7:10]@matrix.T
                np.testing.assert_allclose(pred[0,7:10],imu[3:6],atol=1e-12)
                require(inclination(imu[None,6:],pred[[0]][:,[4,5,6,3]])[0]<1e-5,'mount projection')
            event,rows,axes=evaluate(tag,clock,pred,truth,imu[6:],a['names'])
            runs.append(dict(**event,**pins,**props,torque_sha=torque,state_sha=real.fingerprint(x)))
            metrics.extend(rows);each.extend(axes)
        print(clip,phase,[r['first15_ms'] for r in runs[-5:]],flush=True)
    require(len(runs)==125 and len(metrics)==2250 and len(each)==18000,'counts')
    dest.mkdir()
    for name,data in [('起点',runs),('窗口',metrics),('逐轴',each)]:save(dest,name,data)
    settings=dict(urdf_sha=raw.SHA,device=raw.DEVICE,source='D1',reference=PIN,policy=old['policy'],baseline=old['states'],
        all_anchors=len(schedule),mount=fit,mit_replays=len(schedule)*4,steps=len(clock)*len(schedule)*4,step_ns=int(STEP),
        lag_ns=LAG.tolist(),numpy=np.__version__,mujoco=mj.__version__,independent=False,online=False)
    (dest/'来源.json').write_text(json.dumps(settings,indent=2,ensure_ascii=False)+'\n')
    from .short_report import report
    report(dest,runs,metrics,fit)
if __name__=='__main__':launch(Path(sys.argv[1]))
