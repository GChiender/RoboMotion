"""P37–42, isolated full-body simulations on actual inclined MuJoCo planes."""
import csv, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from s2r_transfer import pose_sim as ps
from s2r_rgb.inputs import sha, write, require
from s2r_rgb.unseen import unseen
from patrol30.body import install, wall

CASES={'flat':(0,False),'up':(1,False),'down':(-1,False),
       'band':(0,True),'up_band':(2,True),'down_band':(-2,True)}
NAMES=['FL','RL','FR','RR']


def plane(scene,deg):
    theta=math.radians(deg)
    return np.array([-math.sin(theta),0.,math.cos(theta)]),np.array([0. if deg>=0 else scene['size'][0],0.,0.])


def mu(x):
    return .15 if 2.6<=x<4.4 else 1.


def ramp(scene,deg):
    w,xml=install(scene)
    if not deg:return w,xml
    spec=ET.fromstring(xml)
    floor=spec.find(".//geom[@name='floor']")
    n,origin=plane(scene,deg)
    quat=[math.cos(math.radians(deg)/2),0.,-math.sin(math.radians(deg)/2),0.]
    floor.set('quat',' '.join(map(str,quat)))
    floor.set('pos',' '.join(map(str,origin)))
    xml=ET.tostring(spec,encoding='unicode')
    m=mj.MjModel.from_xml_string(xml)
    for field in ('body_mass','body_inertia','dof_damping','dof_armature','dof_frictionloss',
                  'jnt_axis','jnt_range','actuator_gear','actuator_ctrlrange','jnt_qposadr','jnt_dofadr'):
        np.testing.assert_array_equal(getattr(m,field),getattr(w.model,field))
    initial=w.data.qpos.copy()
    initial[2]=(initial[2]-(initial[0]-origin[0])*n[0])/n[2]
    initial[3:7]=quat
    w.model=m
    w.data=mj.MjData(m)
    w.data.qpos[:]=initial
    mj.mj_forward(m,w.data)
    np.testing.assert_allclose(w.data.geom_xmat[0].reshape(3,3)[:,2],n,atol=1e-12)
    np.testing.assert_array_equal(w.data.geom_xpos[0],origin)
    return w,xml


class Probe:
    def __init__(self,w,scene,deg,band):
        m=w.model
        self.ids=[m.geom(k+'_foot_0').id for k in NAMES]
        require(m.npair==0 and m.geom(0).name=='floor' and m.geom_friction[0,0]==.5 and
                (m.geom_friction[self.ids,0]==.7).all(),'changed materials')
        self.band=band
        if band:
            m.geom_friction[0,0]=.15
            m.geom_friction[self.ids,0]=1.
        else:
            m.geom_friction[0,0]=1.
        self.n,self.origin=plane(scene,deg)
        self.load,self.mu,self.x,self.seen,self.positions,self.elapsed=[],[],[],set(),[],[]

    def step(self,w,cmd):
        # rooms.integrate with per-wheel spatial material updates before forward dynamics.
        d,m=w.data,w.model
        require(w.period==40 and m.opt.timestep==.0005 and list(w.delay)==[8]*4+[0]*12,'timing')
        if w.previous is None:
            w.aged=(d.qvel[3:6].copy(),w.gravity(),d.qpos[w.qi],d.qvel[w.vi])
        mit=w.actor.step(*w.aged,cmd)
        if w.previous is None:
            w.previous=mit.copy()
            w.previous[:,0]=w.actor.q0
            w.previous[:,1]=0.
        delayed=np.where(w.delay[:,None]>0,w.previous,mit)
        hit=None
        x=d.geom_xpos
        f=m.geom_friction
        for active,a,b in [(delayed,0,8),(mit,8,40)]:
            q,dq,ff,kp,kd,limit=active.T
            cap=np.minimum(limit,w.limit)
            for i in range(a,b):
                tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
                d.ctrl[w.ai]=np.clip(tau,-cap,cap)
                if self.band:
                    for k in self.ids:
                        f[k,0]=mu(x[k,0])
                if i==39:
                    zone_x=x[self.ids,0]
                mj.mj_step(m,d)
                if d.ncon:
                    ids=d.contact.geom
                    if ((ids>0)&(ids<m.body_geomnum[0])).any():
                        hit=wall(d,m)
                        break
                if i==29: gyro,gravity=d.qvel[3:6].copy(),w.gravity()
                if i==35: pos,vel=d.qpos[w.qi],d.qvel[w.vi]
            if hit: break
        if not hit:
            w.previous=mit
            w.aged=(gyro,gravity,pos,vel)
            w.steps+=1
        require(not any(n.number for n in d.warning) and np.isfinite(d.qpos).all() and
                np.isfinite(d.qvel).all(),'integration fault')
        self.x.append(zone_x if not hit else x[self.ids,0])
        self.positions.append(x[self.ids].copy())
        self.elapsed.append(d.time)
        self.capture(w)
        return mit,hit

    def capture(self,w):
        # Contact fields after mj_step are those of the last integrated substep.
        d=w.data
        load=np.zeros(4)
        values=np.zeros(4)
        force=np.empty(6)
        for i,c in enumerate(d.contact):
            left,right=sorted(map(int,c.geom))
            if left!=0:continue
            if right not in self.ids:
                self.issue='non-wheel floor'
                continue
            j=self.ids.index(right)
            target=w.model.geom_friction[right,0] if self.band else 1.
            if c.dim!=3 or not np.all(c.friction[:2]==target):
                self.issue='material mismatch'
            values[j]=c.friction[0]
            mj.mj_contactForce(w.model,d,i,force)
            load[j]+=force[0]
            self.seen.add(right)
        self.load.append(load)
        self.mu.append(values)

    def validate(self,*_):
        require(not hasattr(self,'issue'),getattr(self,'issue',''))
        return self.seen


def work(job):
    scene,case,src,root=job
    deg,band=CASES[case]
    key=scene['id']
    folder=root/case
    w,xml=ramp(scene,deg)
    probe=Probe(w,scene,deg,band)
    with patch.object(ps,'install',lambda s:(w,xml)),patch.object(ps.terrain,'surface',lambda *_:probe.ids),          patch.object(ps.terrain,'validate_contact',probe.validate),patch.object(ps,'integrate',probe.step):
        result=ps.trial(scene,folder,0,0)
    p=folder/key
    with p.with_suffix('.contact.npz').open('xb') as f:
        np.savez_compressed(f,load=probe.load,mu=probe.mu,zone_x=probe.x,centers=probe.positions,
                            normal=probe.n,origin=probe.origin,elapsed=probe.elapsed,legs=NAMES)
    same=ps.compare(src,folder,key) if case=='flat' else []
    print(case,key,result['reason'],result['accepted'],result['actions'],result['sim_s'],flush=True)
    return dict(case=case,id=key,matched=same,xml_sha256=__import__('hashlib').sha256(xml.encode()).hexdigest(),
                files={r.name:sha(r) for r in folder.glob(key+'.*')})


def run(src,lock,root):
    layouts=unseen()
    ref=json.loads((src/'center/plan.json').read_text())['inputs']
    require(sha(lock)==ref['frozen42.sha256'],'lock')
    for line in lock.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(Path(name))==digest,'frozen inputs')
    require(sha(src/'layouts.json')==ref['layouts.json'] and json.loads((src/'layouts.json').read_text())==layouts,'maps')
    with (src.parent/'巡检索引/整圈96.csv').open(encoding='utf-8-sig') as f:
        known={r['layout']:r for r in csv.DictReader(f) if r['split']=='new' and r['variant']=='center' and float(r['mu'])==1.}
    for s in layouts:
        r=known[s['id']]
        p=src/'center/mu_100'/(s['id']+'.npz')
        require(sha(p)==r['trajectory_sha256'] and sha(p.with_suffix('.json'))==r['decision_sha256'],'baseline')
    root.mkdir()
    for case in CASES:(root/case).mkdir()
    sources=[Path(__file__),Path(ps.__file__),Path(ps.terrain.__file__),lock,lock.parents[2]/'task_p30w_s2r_recheck/grade/plan.md']
    write(root/'plan.json',dict(cases=CASES,inputs=ref,code={p.name:sha(p) for p in sources},layouts=layouts,
            gates=dict(position=.08,angle=5.,speed=.01,omega=.05,window_ms=500,route=.12,clearance=.67,
               height=.25,tilt_deg=45.,max_stop_ms=2200,min_resume_ms=2000,checks=3,all_wheels=True),
            band=[2.6,4.4],mu=[1.,.15],clock_ms=[.5,20,200],mujoco=mj.__version__,numpy=np.__version__,
            groups='full simulation, same scenes and oracle pose',workers=8))
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(work,[(s,k,src,root) for k in CASES for s in layouts]))
    write(root/'runs.json',results)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
