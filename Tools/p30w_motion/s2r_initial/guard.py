"""Offline parametric interventions in the sealed P30W jointloop simulation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json,math,sys
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np
from s2r_jointloop import ramp
from s2r_jointloop import mission as m

route=m.gc.plan
CASES=('base','onset','triple','small','jitter','pair_loss','gpt')
# starting x, initial route delta, plane angle, material band, additional payload, fixed crossing time
LAYOUTS=[
 (3.2,(2.4,0.),-1.5,True,3.,800),
 (6.,(2.4,0.),2.5,False,6.,1000),
 (3.6,(0.,2.4),-2.,True,4.,1200),
 (6.,(0.,-2.4),1.5,False,0.,1400),
 (6.,(-2.4,.2),-1.5,False,6.,1600),
 (3.6,(-2.4,-.2),1.5,True,2.,2600),
 (6.,(-2.2,.8),2.5,False,4.,3800),
 (6.,(-2.2,-.8),-2.,False,0.,4000),
]


def matrix():
    jobs=[]
    for i,(x,(dx,dy),slope,band,load,start) in enumerate(LAYOUTS):
        sid='P'+str(i+49)
        scene=dict(id=sid,name='首段制动'+sid,size=[12.,10.],start=[x,5.],
            points=[[round(x+dx,2),5.+dy],[9.8,8.],[1.6,8.]],
            boxes=[[2.,1.2,3.+.2*i,2.,1.3],[6.8,2.6,8.2,3.+.2*i,1.5],
                   [8.6,5.8,9.2,6.8,1.1]])
        kind='straight' if i<2 else 'corner' if i<4 else 'uturn'
        terrain='plane'+sid
        for case in CASES:
            for model in ['sr9','fit1']:
                for brake in ['flat12','ramp8']:
                    mode=case+'_'+brake
                    name='_'.join([sid,model,terrain,mode])
                    jobs.append(dict(name=name,scene=scene,kind=kind,slope=slope,band=band,load=load,
                                 heading=math.degrees(math.atan2(dy,dx)),start=start,model=model,case=case,
                                 brake=brake,mode=mode,terrain=terrain,limit=start+9800))
    return jobs


def payload(model,data,kg):
    """Solid sphere at the original body center of mass. No added collision geometry."""
    idx=model.body('base_link').id
    before=model.body_mass.sum()
    pose=data.qpos.copy()
    if kg:
        model.body_mass[idx]+=kg
        model.body_inertia[idx]+=.4*kg*.12**2
        mj.mj_setConst(model,mj.MjData(model))
        mj.mj_forward(model,data)
    np.testing.assert_array_equal(pose,data.qpos)
    m.require(abs(float(model.body_subtreemass[0])-before-kg)<1.e-7,'mass mismatch')
    return dict(total_kg=float(model.body_mass.sum()),body_kg=float(model.body_mass[idx]),
                inertia_kg_m2=model.body_inertia[idx].tolist())


def pulse(case,kind,age):
    w=np.zeros(6)
    if case=='triple':
        for start,force in ((1600,27.),(2840,-32.),(4120,24.)):
            if start<=age<start+100:
                w[1]=force
                w[5]=force/6.
    if case=='onset':
        at=160 if kind=='straight' else 280
        if at<=age<at+120:
            w[0]=32.
            w[5]=6.
    return w


def noise(case,age):
    if case not in ('small','jitter') or age<0:return (0.,0.,0.)
    if case=='jitter' and age<2200:return (0.,0.,0.)
    a=.0002 if case=='jitter' else .00002
    return (a*math.sin(.031*age),a*math.cos(.027*age),.008*math.cos(.041*age))


def simulate(task):
    out,job=task
    true_setup=m.setup
    raw=m.packet
    at=job['start']
    case=job['case']
    world={}
    inputs=[]
    now=0
    def setup(*args):
        w,p=true_setup(*args)
        world.update(payload(w.model,w.data,job['load']))
        world['delay_ticks']=list(map(int,w.delay))
        world['wheel_damping']=w.model.dof_damping[w.vi[-4:]].tolist()
        world['wheel_armature']=w.model.dof_armature[w.vi[-4:]].tolist()
        world['wheel_loss']=w.model.dof_frictionloss[w.vi[-4:]].tolist()
        world['floor_mu']=float(w.model.geom_friction[0,0])
        world['floor_normal']=w.data.geom_xmat[0].reshape(3,3)[:,2].tolist()
        world['wheel_cap']=np.asarray(w.limit)[-4:].tolist()
        return w,p
    def packet(w):
        x,y,h,gz=raw(w)
        a,b,g=noise(case,now-at)
        return x+a,y+b,h,gz+g
    class Sensors(m.Sensors):
        def __init__(self,scene,mode,seed):
            super().__init__(scene,case,seed)
        def update(self,t,w,monitor,goal,trigger):
            nonlocal now
            now=t
            f=pulse(case,job['kind'],t-at)
            w.data.xfrc_applied[w.model.body('base_link').id,:]=f
            if t>=0:inputs.append([t,*f,*noise(case,t-at)])
            return super().update(t,w,monitor,goal,t==at)
    with ExitStack() as ctx:
        ctx.enter_context(patch.dict(m.gc.EXTRA,{job['terrain']:(job['slope'],job['band'])}))
        ctx.enter_context(patch.object(m,'setup',setup))
        ctx.enter_context(patch.object(m,'packet',packet))
        ctx.enter_context(patch.object(m,'Sensors',Sensors))
        if job['brake']=='ramp8':
            ctx.enter_context(patch.object(ramp.hold_plant,'Hold',ramp.Ramp))
        result=m.trial((out,job['scene'],job['terrain'],job['model'],job['mode'],job['limit']))
    m.require(result['name']==job['name'],'name')
    folder=out/job['name']
    meta=folder/'stimulus.json'
    m.write(meta,dict(world=world,inputs=inputs))
    result.update(stimulus=m.sha(meta),bytes=sum(p.stat().st_size for p in folder.iterdir()))
    return result


def run(out,workers):
    m.require(1<=workers<=6,'workers')
    jobs=matrix()
    out.mkdir()
    root=Path(__file__).resolve().parents[3]
    files=[Path(__file__),Path(ramp.__file__),Path(m.__file__),Path(ramp.hold_plant.__file__),
           Path(m.gt.__file__),Path(m.gc.__file__),root/'unit_tests/task_p30w_s2r_initial/guard/plan.md']
    m.write(out/'design.json',dict(jobs=jobs,sources={str(p.relative_to(root)):m.sha(p) for p in files}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(simulate,[(out,j) for j in jobs]))
    m.write(out/'results.json',results)
    print('final',len(results),sum(r['bytes'] for r in results))


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
