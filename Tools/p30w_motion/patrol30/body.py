"""Offline, free-base P30W in rooms. Uses simulated pose, no robot transport."""
from pathlib import Path
import hashlib, json, math, os, sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r.native import World, Modes, CFG
from policy_live import SOURCE
from policy_input import HASHES
from geometry import bundle
from s2r import DT

def wall(d,m):
    for idx in d.contact.geom.reshape(-1):
        if idx>0 and m.geom_bodyid[idx]==0:
            return m.geom(idx).name
    return None

def install(scene):
    sx,sy=scene['start']
    width,height=scene['size']
    for x,y,u,v,h in scene['boxes']:
        if not (0<=x<u<=width and 0<=y<v<=height and h>0 and np.isfinite([x,y,u,v,h]).all()):
            raise ValueError('invalid obstacle')
    if not (0<sx<width and 0<sy<height):
        raise ValueError('invalid start')
    w=World()
    original=w.model
    spec=ET.fromstring(bundle(SOURCE)[1])
    spec.find('option').set('timestep',str(original.opt.timestep))
    base=spec.find("worldbody/body[@name='base_link']")
    base.set('pos',f'{sx} {sy} 0.6')
    for j in base.iter('joint'):
        joint=original.joint(j.get('name'))
        vid=joint.dofadr[0]
        j.set('ref',str(original.qpos0[joint.qposadr[0]]))
        j.set('armature',str(original.dof_armature[vid]))
        j.set('damping',str(original.dof_damping[vid]))
    boxes=[(-.1,0,0,height,2.5),(width,0,width+.1,height,2.5),
           (0,-.1,width,0,2.5),(0,height,width,height+.1,2.5),*scene['boxes']]
    for i,(x,y,u,v,h) in enumerate(boxes):
        ET.SubElement(spec.find('worldbody'),'geom',name=f'room_{i}',type='box',
                      size=f'{(u-x)/2} {(v-y)/2} {h/2}',pos=f'{(u+x)/2} {(v+y)/2} {h/2}',
                      contype='2',conaffinity='7',condim='3',rgba='0.4 0.5 0.57 1')
    xml=ET.tostring(spec,encoding='unicode')
    model=mj.MjModel.from_xml_string(xml)
    for field in ['body_mass','body_inertia','dof_damping','dof_armature','dof_frictionloss',
                  'jnt_axis','jnt_range','actuator_gear','actuator_ctrlrange','jnt_qposadr','jnt_dofadr']:
        np.testing.assert_array_equal(getattr(original,field),getattr(model,field))
    np.testing.assert_array_equal(original.qpos0[2:],model.qpos0[2:])
    for j in range(1,original.ngeom):
        item=model.geom(original.geom(j).name)
        for field in ['size','quat','pos','friction']:
            np.testing.assert_array_equal(getattr(item,field),getattr(original.geom(j),field))
    w.model=model
    w.data=mj.MjData(model)
    w.reset()
    w.data.qpos[:2]=[sx,sy]
    mj.mj_forward(model,w.data)
    return w,xml

class PatrolModes(Modes):
    """Explicit simulation-only mode selection. No board cutoff or SE2 arbiter."""
    def step(self,omega,gravity,q,dq,command):
        if np.allclose(command,0,rtol=0,atol=1e-10):
            return self.driver.step(False,omega,gravity,q,dq,0.)
        if self.driver.mode is not True:
            self.driver.walk.reset()
        self.driver.mode=True
        return self.driver.walk.step(omega,gravity,q,dq,command)

def heading(q):
    w,x,y,z=q[3:7]
    return math.atan2(2*(z*w+x*y),w*w+x*x-y*y-z*z)

def steer(q,point):
    dx,dy=point-q[:2]
    error=math.remainder(math.atan2(dy,dx)-heading(q),2*math.pi)
    vx=min(.2,math.hypot(dx,dy)*.8)*max(0.,1-abs(error)/.5)
    return np.array([vx,0.,min(.65,max(-.65,1.65*error))])

def step(w,cmd):
    """Same per-axis delay and effort clipping as World.step, with substep contact checks."""
    m,d=w.model,w.data
    mit=w.actor.step(d.qvel[3:6],w.gravity(),d.qpos[w.qi],d.qvel[w.vi],cmd)
    if w.previous is None:
        w.previous=mit.copy()
        w.previous[:,0]=w.actor.q0
        w.previous[:,1]=0.
    first=np.where(w.delay[:,None]>0,w.previous,mit)
    split=w.delay.max()
    if np.any((w.delay!=0)&(w.delay!=split)):
        raise ValueError('delay profile')
    for active,count in [(first,split),(mit,w.period-split)]:
        q,dq,ff,kp,kd,cap=active.T
        cap=np.minimum(cap,w.limit)
        for _ in range(count):
            tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
            d.ctrl[w.ai]=np.clip(tau,-cap,cap)
            mj.mj_step(m,d)
            # Compiled order is plane 0, then fixed room boxes, then all robot bodies.
            if d.ncon:
                ids=d.contact.geom
                for col in (0,1):
                    hit=ids[:,col]
                    if ((hit>0)&(hit<m.body_geomnum[0])).any():
                        return mit,wall(d,m)
    w.previous=mit
    w.steps+=1
    if any(x.number for x in d.warning) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
        raise RuntimeError('MuJoCo integration fault')
    return mit,None

def circuit(scene):
    from patrol30.route import path
    route=[scene['start']]
    stops=[]
    for target in [*scene['points'],scene['start']]:
        route.extend(path(scene,route[-1],target)[1:])
        stops.append(len(route)-1)
    return route,stops

def precision_command(q,a,b,lateral=False):
    delta=b-a
    tangent=delta/np.linalg.norm(delta)
    ahead=float((b-q[:2])@tangent)
    if ahead>.35:return steer(q,b),False
    # Avoid chasing singular line of sight at the target. Servo relative to the approach tangent.
    desired=math.atan2(tangent[1],tangent[0])
    error=math.remainder(desired-heading(q),2*math.pi)
    if lateral:
        cross=tangent[0]*(b[1]-q[1])-tangent[1]*(b[0]-q[0])
        side=np.clip(1.9*cross+.13*math.sin(error),-.105,.105)
        if abs(error)>=.25:side=0.
        return np.array([.15 if abs(error)<.25 else 0.,side,np.clip(5.6*error,-.65,.65)]),ahead<=.027
    return np.array([.15 if abs(error)<.25 else 0.,0.,np.clip(3.2*error,-.65,.65)]),ahead<=.027

def rollout(scene,route,stops=None,precision=False):
    w,xml=install(scene)
    w.actor=PatrolModes(w)
    route=np.asarray(route,float)
    stops=stops or [len(route)-1]
    stop_log=[]
    goals=[*scene['points'],scene['start']] if len(stops)>1 else [scene['points'][0]]
    if len(route)<2 or not np.allclose(route[0],scene['start']) or not np.allclose(route[stops],goals):
        raise ValueError('first-leg path')
    if w.model.geom(0).name!='floor' or w.model.body_geomnum[0]!=len(scene['boxes'])+5:
        raise ValueError('unexpected world contact order')
    data=w.data
    t=[];state=[];cmds=[];acts=[];indices=[];response=[];requested=[]
    reference=1
    stopped=None
    velocity=np.zeros(3)
    status='timeout';hit=None
    length=float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
    limit=math.ceil((length/.10+len(route)*5+8)/DT)
    for i in range(limit):
        if i<80 or stopped is not None: target=np.zeros(3)
        else:
            while reference<len(route):
                if precision and reference in stops:
                    target,brake=precision_command(data.qpos,route[reference-1],route[reference],precision=='lateral')
                    if brake:stopped=i
                    break
                if np.linalg.norm(route[reference]-data.qpos[:2])>=.12:break
                if reference in stops:
                    stopped=i
                    break
                reference+=1
            if stopped is not None:
                target=np.zeros(3)
            elif not precision or reference not in stops:
                target=steer(data.qpos,route[reference])
        velocity+=np.clip(target-velocity,[-.02,-.012,-.04],[.02,.012,.04])
        mit,hit=step(w,velocity)
        t.append(data.time);indices.append(reference)
        state.append(np.r_[data.qpos[:7],data.qvel[:6],data.qpos[w.qi],data.qvel[w.vi]])
        cmds.append(velocity.copy());acts.append(mit);response.append(data.ctrl[w.ai].copy());requested.append(target)
        if hit:status='collision';break
        if 2*(data.qpos[4]**2+data.qpos[5]**2)>1-math.cos(math.pi/4) or data.qpos[2]<.25:
            status='unstable';break
        if stopped is not None and i-stopped>=99:
            window=np.array(state[-25:])
            dx,dy=route[reference]-route[reference-1]
            yaw=heading(data.qpos)
            ed=math.degrees(math.remainder(yaw-math.atan2(dy,dx),2*math.pi))
            stop_log.append(dict(yaw_deg=math.degrees(yaw),heading_error_deg=ed,index=reference,target=route[reference].tolist(),start_step=stopped,
                end_step=i,request_s=stopped*DT,done_s=(i+1)*DT,
                xy=data.qpos[:2].tolist(),error_m=float(np.linalg.norm(data.qpos[:2]-route[reference])),
                speed_mps=float(np.linalg.norm(window[:,7:9],axis=1).max()),yaw_rps=float(abs(window[:,12]).max())))
            if reference==len(route)-1:
                status='stop_window';break
            reference+=1
            stopped=None
    v=np.array(state)
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(v[:,4:6]**2,axis=1),-1.,1.)))
    speed=np.linalg.norm(v[:,7:9],axis=1)
    dist=np.linalg.norm(v[:,:2]-route[-1],axis=1)
    scalar=dict(precision=precision,stops=stop_log,id=scene['id'],name=scene['name'],route=route.tolist(),path_m=length,collision=hit,
                status=status,sim_s=t[-1],samples=len(t),stop_requested_s=None if stopped is None else stopped*DT,
                final_error_m=float(dist[-1]),peak_tilt_deg=float(tilt.max()),
                final_half_max_speed_mps=float(speed[-25:].max()),
                final_half_max_yaw_rps=float(abs(v[-25:,12]).max()),
                peak_speed_mps=float(speed.max()),actual_path_m=float(np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).sum()),
                xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),urdf_sha256=w.robot.sources['urdf_sha256'],
                max_yaw_request=float(abs(np.array(cmds)[:,2]).max()),ngeom=w.model.ngeom)
    arrays=dict(t_s=t,xyz=v[:,:3],quat_wxyz=v[:,3:7],linear_world=v[:,7:10],angular_body=v[:,10:13],
                q=v[:,13:29],dq=v[:,29:45],names=w.actor.driver.walk.names,tau_end=response,
                mit=acts,slew_se2=cmds,requested_se2=requested,path_index=indices,route=route)
    return scalar,arrays,xml

def write(p,obj):
    with p.open('x') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False)

def job(args):
    out,scene,route,stops,precision=args
    meta,arrays,xml=rollout(scene,route,stops,precision)
    prefix=out/scene['id']
    with prefix.with_suffix('.xml').open('x') as f:f.write(xml)
    with prefix.with_suffix('.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    meta['trajectory_sha256']=hashlib.sha256(prefix.with_suffix('.npz').read_bytes()).hexdigest()
    write(prefix.with_suffix('.json'),meta)
    print(meta['id'],meta['status'],meta['final_error_m'],meta['peak_tilt_deg'],flush=True)
    return meta

def run(out,full=False,precision=False):
    from patrol30.scenes import scenes
    from patrol30.route import path
    entries=scenes()
    if [r['id'] for r in entries]!=[f'P{i:02}' for i in range(1,31)]:
        raise ValueError('expected 30 scenes')
    if full:jobs=[(out,s,*circuit(s),precision) for s in entries]
    else:jobs=[(out,s,path(s,s['start'],s['points'][0]),None,precision) for s in entries]
    out.mkdir(mode=0o700,parents=True)
    with ProcessPoolExecutor(max_workers=15 if full else 5) as executor:rows=list(executor.map(job,jobs))
    data=dict(scope=('three points and return' if full else 'first leg only')+', synthetic localization and static rooms; no Agent, firmware or real-world execution',
              mujoco=mj.__version__,step_s=.0005,policy_s=.02,onnx=HASHES,
              count=len(rows),stop_windows=sum(r['status']=='stop_window' for r in rows),
              contacts=sum(r['status']=='collision' for r in rows),rows=rows)
    write(out/'metrics.json',data)
    print('stop windows',data['stop_windows'],'room collisions',data['contacts'])
if __name__=='__main__':run(Path(sys.argv[1]),'--full' in sys.argv[2:],'lateral' if '--lateral' in sys.argv[2:] else '--precise' in sys.argv[2:])
