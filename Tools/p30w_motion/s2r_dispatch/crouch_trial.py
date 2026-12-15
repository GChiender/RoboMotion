"""MuJoCo-only postures, comparing frozen recorded targets with state-aligned simulated motion."""
import copy, json, sys, math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_jointloop import mission as sim,ramp
from s2r_traction import hold_plant
from s2r_settle.park_score import stop25,angles,review
from . import crouch as c
from .crouch import need,MS,STEP,P,LEG,FOOT

GROUP=('foot','thigh','base','calf','other')
LABEL=('x','y','z','qw','qx','qy','qz','vx','vy','vz','gx','gy','gz')
TRAJECTORY=LABEL+tuple('q_'+s for s in c.src.NAMES)+tuple('v_'+s for s in c.src.NAMES)
DETECT_TO_BRANCH=5000


def permit(flags,graph):
    return (flags.shape==(101,5) and np.all(flags==1) and len(graph)>=10 and np.all(graph==1))


def active(stamps,grid,lag):
    index=np.searchsorted(stamps,grid[:,None]-lag*STEP,'right')-1
    need(index.min()>=0,'missing lag context')
    return index


def up(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1)


def gate(legs,wheels,gyro,gravity,peak):
    return bool(max(legs)<=.02 and max(wheels)<=.15 and max(gyro)<=.05 and gravity<=1. and peak<=3.)


def setup(scene,model,brake):
    with patch.object(hold_plant,'Hold',ramp.Ramp if brake=='ramp' else hold_plant.Hold):
        w,p=sim.setup(scene,'flat',model)
    ix=np.array([w.actor.driver.walk.names.index(n) for n in c.src.NAMES])
    need((w.limit[ix][LEG]==150).all() and (w.limit[ix][FOOT]==60).all(),'effort cap')
    need(w.model.opt.timestep==.0005 and len(set(ix))==16,'clock axes')
    return w,p,ix


def at_rest(row,scene):
    trace=c.PARK/row['file']
    old=c.SOURCE/row['brake']/trace.stem.rsplit('_',1)[0]/'trace.npz'
    need(c.sha(trace)==row['sha'] and c.sha(old)==row['prefix'],'loss sources')
    with np.load(old) as a,np.load(trace) as f:
        warm=a['warm'];cmd=a['command'];plant=a['plant'];u=a['mit']
        channels=f['channels'];truth=f['state'];graph=f['graph'];start=int(f['detected_ms'])
    w,p,ix=setup(scene,row['model'],row['brake'])
    q,v=w.data.qpos,w.data.qvel
    z=np.zeros(3)
    for val in warm:
        _,hit=p.step(w,z)
        need(not hit and np.array_equal(np.r_[q[:7],v[:6]],val),'warm')
    j=DETECT_TO_BRANCH//20
    for i in range(start//20+j):
        value,hit=p.step(w,cmd[i] if i<len(cmd) else z)
        need(not hit and not hasattr(p,'issue'),'prefix contact')
        if i<len(cmd):
            need(np.array_equal(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]],plant[i]) and np.array_equal(value,u[i]),'short loss')
        k=i+1-start//20
        if k>=0:need(np.array_equal(np.r_[q[:7],v[:6]],truth[k]),'long loss')
    # Last causal inputs at branch-20 ms. Check truth as an independent audit only.
    a=channels[j-101:j]
    t=graph[:,0]-start
    g=review(graph[(t>=DETECT_TO_BRANCH-2020)&(t<DETECT_TO_BRANCH)])
    flags=np.stack((a[:,2],a[:,3],a[:,4]==0,a[:,5]==0,a[:,6]==0),axis=1)
    need(permit(flags,g),'permission missing')
    need(stop25(truth[:j+1])[-102:].all(),'post hoc truth check')
    return w,ix,truth[j:],dict(branch_ms=start+DETECT_TO_BRANCH,observer_ticks=101,review_ticks=len(g),
        loss_file=row['file'],loss_sha=row['sha'],evidence_ms=DETECT_TO_BRANCH,model=row['model'],brake=row['brake'],
        mode=row['mode'],id=row['id'])


def init_replay(scene,model,w,first):
    bot,_,ix=setup(scene,model,'fixed')
    # Use a preceding real sample. The pose's root translation is not observed.
    j=w['send_ns'].searchsorted(first-40*MS)
    t0=int(w['send_ns'][j])
    k=w['raw_imu_send_ns'].searchsorted(t0)-1
    need(w['raw_imu_mono_ns'][k]<w['mono_ns'][j] and t0-w['raw_imu_send_ns'][k]<10*MS,'causal IMU')
    imu=w['raw_imu'][k]
    qi=bot.qi[ix];vi=bot.vi[ix]
    d=bot.data
    mj.mj_resetData(bot.model,d)
    d.qpos[:3]=[*scene['start'],0]
    d.qpos[3:7]=imu[[9,6,7,8]]/np.linalg.norm(imu[6:])
    d.qvel[3:6]=imu[3:6]
    d.qpos[qi]=w['q'][j];d.qvel[vi]=w['dq'][j]
    mj.mj_kinematics(bot.model,d)
    d.qpos[2]=c.stand.dyn.ground_height(bot.model,d)
    mj.mj_forward(bot.model,d)
    return bot,ix,t0


def integrate(w,ix,start,end,times,targets):
    """Compute effort entirely in memory. Keep state and contact diagnostics, never the motor program."""
    m,d=w.model,w.data
    qi=w.qi[ix];vi=w.vi[ix];ai=np.asarray(w.ai)[ix]
    cap=w.limit[ix]
    lag=w.delay[ix]
    grid=np.arange(start,end,STEP,dtype=np.int64)
    idx=active(times,grid,lag)
    n=len(grid)
    states=np.empty((n+1,45));tau=np.empty((n,16));clipped=np.empty((n,16),bool)
    contact=np.zeros((n,5));depth=np.zeros(n);feet=np.zeros((n,4))
    ids=[m.geom(i).name for i in range(m.ngeom)]
    groups=[next((j for j,g in enumerate(GROUP[:-1]) if g in name),4) for name in ids]
    feet_idx={m.geom(k+'_foot_0').id:j for j,k in enumerate(('FL','RL','FR','RR'))}
    force=np.empty(6);z=np.arange(16)
    events={};bad=set();dt0=float(d.time)
    entry=float(abs(targets[np.searchsorted(times,start,'right')-1,LEG,0]-d.qpos[qi[LEG]]).max())
    for i in range(n):
        states[i,:7]=d.qpos[:7];states[i,7:13]=d.qvel[:6]
        states[i,13:29]=d.qpos[qi];states[i,29:]=d.qvel[vi]
        q,dq,ff,kp,kd,eff=targets[idx[i],z].T
        f=ff+kp*(q-states[i,13:29])+kd*(dq-states[i,29:])
        limit=np.minimum(cap,eff)
        tau[i]=f
        clipped[i]=abs(f)>limit
        d.ctrl[ai]=np.clip(f,-limit,limit)
        mj.mj_step(m,d)
        for l,point in enumerate(d.contact):
            g,h=sorted(point.geom)
            if g!=0:
                bad.add(ids[g]+'-'+ids[h])
                continue
            if point.efc_address<0:continue
            mj.mj_contactForce(m,d,l,force)
            if force[0]<=0:continue
            events.setdefault(ids[h],i*.5)
            contact[i,groups[h]]+=force[0]
            depth[i]=max(depth[i],-point.dist)
            if h in feet_idx:feet[i,feet_idx[h]]+=force[0]
    states[-1]=np.r_[d.qpos[:7],d.qvel[:6],d.qpos[qi],d.qvel[vi]]
    need(np.isfinite(states).all() and not any(v.number for v in d.warning),'integration warning')
    need(abs(d.time-dt0-n*.0005)<1e-7,'solver time')
    return dict(states=states,contact=contact,depth=depth,feet=feet,tau=tau,clip=clipped,
                grid=np.r_[grid,start+n*STEP],entry=entry,events=events,bad=sorted(bad))


def virtual(w,ix,mode,seed,seconds):
    # State-continuous simulation with the previous lag history; no hardware-facing actor.
    frames=c.shape(seed,mode)
    start=c.records()['A2A3']
    context,spans=start
    k,j=context['raw_target_send_ns'].searchsorted([spans[0][1],spans[1][1]])
    start_template=context['raw_target'][k,:,:6]
    end_template=context['raw_target'][j,:,:6] if mode=='sit_down' else start_template
    # At the final sit target the archived controller switches directly to passive.
    if mode=='sit_down':frames=frames[:-1]
    duration=len(frames)*P
    times=np.r_[np.int64(-10*MS),np.arange(len(frames)+1,dtype='i8')*P]
    values=np.repeat(start_template[None,:,:],len(times),axis=0)
    values[0]=w.previous[ix]
    values[1:-1,LEG,0]=frames
    values[-1]=end_template
    if mode=='stand':values[-1,LEG,0]=frames[-1]
    values[1:,FOOT,0]=0.
    series=integrate(w,ix,0,duration+int(seconds*1e9),times,values)
    w.previous=values[-1,np.argsort(ix)]
    return series,int(duration)


def raw_branch(bot,ix):
    w,spans=c.records()['D27']
    start=spans[0][1];end=spans[-1][2]
    t=w['raw_target_send_ns']
    i,j=t.searchsorted([start,end])
    times=np.r_[start-10*MS,t[i:j]]
    hist=np.concatenate((bot.previous[ix][None,:,:],w['raw_target'][i:j,:,:6]))
    return integrate(bot,ix,start,end,times,hist),spans[0][2]-start


def summarize(a,boundary):
    s=a['states'];rel=a['grid']-a['grid'][0]
    y=angles(s)
    tilt=np.degrees(np.arccos(np.clip(up(s[:,3:7])[:,2],-1,1)))
    w,x,q,z=s[:,3:7].T
    roll=np.arctan2(2*(w*x+q*z),1-2*(x*x+q*q))
    pitch=np.arcsin(np.clip(2*(w*q-z*x),-1,1))
    peak_orient=np.maximum(abs(roll),abs(pitch))
    norm=np.linalg.norm(s[:,:2]-s[0,:2],axis=1)
    k=int(np.searchsorted(rel,boundary))
    load=a['contact']
    abs_tau=abs(a['tau'])
    def first(bits):
        ix=np.flatnonzero(bits)
        return float(ix[0]*.5) if len(ix) else None
    rest=stop25(s[::40])
    tail=s[-4001:]
    ms=(rel[-1]-boundary)/MS
    v=s[:,29:]; joint=abs(v)
    window=(load[:,1:].sum(axis=1)>0)
    floor_no_contact=(load.sum(axis=1)<1)
    return dict(duration_ms=float(rel[-1]/MS),active_ms=float(boundary/MS),entry_rad=a['entry'],
        entry_peak_nm=float(abs_tau[:40,:][...,LEG].max()),peak_nm=float(abs_tau[:,LEG].max()),
        wheel_nm=float(abs_tau[:,FOOT].max()),clip_steps=int(a['clip'].any(axis=1).sum()),
        peak_rad_s=float(joint.max()),legs_rad_s=float(joint[:,LEG].max()),wheels_rad_s=float(joint[:,FOOT].max()),
        peak_orientation_rad=float(peak_orient.max()),max_tilt_deg=float(tilt.max()),
        drop_m=float(s[0,2]-s[:,2].min()),initial_z=float(s[0,2]),low_z=float(s[:,2].min()),end_z=float(s[-1,2]),
        min_height_ms=first(s[:,2]<.25),max_yaw_deg=float(abs(y-y[0]).max()),max_xy_mm=float(norm.max()*1e3),
        final_mm=float(norm[-1]*1e3),final_yaw_delta_deg=float(y[-1]-y[0]),peak_force_N=float(load.sum(axis=1).max()),
        peak_depth_mm=float(a['depth'].max()*1000),first_nonwheel_ms=first(window),first_body_ms=first(load[:,2]>0),
        first_thigh_ms=first(load[:,1]>0),first_no_contact_ms=first(floor_no_contact),air_steps=int(floor_no_contact.sum()),
        unexpected=';'.join(a['bad']),last_support_N=load[-1].tolist(),final_wheels=a['feet'][-1].tolist(),
        final_axial=float(abs(v[-1]).max()),terminal_stop=bool(rest[-1]),long_stop=bool(ms>=2020 and rest[-101:].all()),
        near_stop=bool(np.linalg.norm(tail[:,7:9],axis=1).max()<=.01 and abs(tail[:,12]).max()<=.05),
        events=a['events'],end_q=s[-1,13:29].tolist(),active_end_z=float(s[k,2]),
        end_roll_deg=float(np.degrees(roll[-1])),end_pitch_deg=float(np.degrees(pitch[-1])),
        old_gate=bool(not window.any() and s[:,2].min()>=.25),floor_calf=bool((load[:,3:]>0).any()))


def compact(a,prefix,data):
    k=np.unique(np.r_[np.arange(0,len(a['states']),40),len(a['states'])-1])
    data[prefix+'_pose']=a['states'][k].astype('f4')
    data[prefix+'_ms']=(a['grid'][k]-a['grid'][0])*.000001
    for name in ('contact','depth','feet'):
        data[prefix+'_'+name]=a[name][np.minimum(k,len(a[name])-1)].astype('f4')


def check_pose(summary,rise=False):
    return (not summary['unexpected'] and not summary['floor_calf'] and
            summary['peak_orientation_rad']<=(.7 if rise else .5) and
            summary['peak_rad_s']<=10. and summary['peak_depth_mm']<=10 and
            summary['clip_steps']==0 and summary['air_steps']==0)


def evaluate(row,scene,dest=None):
    w,ix,hold,info=at_rest(row,scene)
    initial=copy.copy(w.data); old=w.previous.copy()
    arrays=dict(labels=TRAJECTORY,contact_names=GROUP,standing=hold.astype('f4'))
    # D27 has 300 ms of validated passive hold; compare that exact common span.
    trace,dur=raw_branch(w,ix)
    raw=summarize(trace,dur)
    raw['screen']=check_pose(raw)
    compact(trace,'d27',arrays)
    w.data=initial;w.previous=old
    seed=w.aged[2][ix][LEG].copy()
    down,dur=virtual(w,ix,'sit_down',seed,5.)
    need(np.array_equal(trace['states'][0],down['states'][0]),'branch reset')
    sit=summarize(down,dur)
    side=angles(down['states'])[0]*np.pi/180
    dx,dy=down['states'][-1,:2]-down['states'][0,:2]
    sit['longitudinal_mm']=float((dx*np.cos(side)+dy*np.sin(side))*1000)
    sit['lateral_mm']=float((-dx*np.sin(side)+dy*np.cos(side))*1000)
    sit['last_half_s_mm']=float(np.linalg.norm(down['states'][-1,:2]-down['states'][-1001,:2])*1000)
    sit['screen']=check_pose(sit)
    compact(down,'align',arrays)
    info.update(raw=raw,sit=sit,rise=None,hold_max_mm=float(np.linalg.norm(hold[:,:2]-hold[0,:2],axis=1).max()*1000),
                hold_yaw_deg=float(abs(angles(hold)-angles(hold)[0]).max()))
    # Separate counterfactual only. No dispatch, approval or autonomous recovery after the branch.
    if sit['long_stop'] and sit['near_stop'] and sit['screen'] and sit['last_support_N'][2]>0:
        seed=down['states'][-6,13:29][LEG].copy()
        uptrace,dur=virtual(w,ix,'stand',seed,5.)
        need(np.array_equal(down['states'][-1],uptrace['states'][0]),'recovery continuity')
        rise=summarize(uptrace,dur)
        rise['screen']=check_pose(rise,True)
        rise['loop_height_mm']=float((uptrace['states'][-1,2]-down['states'][0,2])*1000)
        rise['loop_leg_rad']=float(abs((uptrace['states'][-1,13:29]-down['states'][0,13:29])[LEG]).max())
        rise['loop_mm']=float(np.linalg.norm(uptrace['states'][-1,:2]-down['states'][0,:2])*1000)
        rise['loop_yaw_deg']=float(angles(uptrace['states'])[-1]-angles(down['states'])[0])
        rise['full_support']=bool((uptrace['feet'][-4000:]>0).all() and not uptrace['contact'][-4000:,1:].any())
        compact(uptrace,'stand',arrays)
        info['rise']=rise
    if dest:
        name='_'.join(info[k] for k in ('id','model','mode','brake'))
        with (dest/'试次'/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**arrays)
        with (dest/'试次'/(name+'.json')).open('x') as f:json.dump(info,f,ensure_ascii=False,indent=2,allow_nan=False)
    return info


def cases():
    maps=json.loads(c.MAP.read_bytes())
    rows=[r for r in c.read(c.PARK/'逐次.csv') if r['id'] in c.SELECT]
    need(len(rows)==len({(r['id'],r['mode'],r['brake'],r['model']) for r in rows})==48,'coverage')
    return [(r,dict(maps[r['id']],id=r['id'],name=r['label'])) for r in rows]


if __name__=='__main__':
    c.offline()
    print(evaluate(*cases()[int(sys.argv[1])]))
