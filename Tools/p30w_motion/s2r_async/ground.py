"""Frozen paired holdout. No transport and no graph permissions from truth."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json,sys,math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_dispatch import mission as d,spin
from s2r_dispatch.audit import load,sha,require
from s2r_jointloop import mission as sim
from s2r_recheck import grade
from s2r_traction import hold_plant
from s2r_rgb.maps import footprint
from patrol30.route import clear

ROOT=Path(__file__).resolve().parents[3]
EVID=ROOT/'unit_tests/task_p30w_s2r_async/ground'
HISTORY=Path.home()/'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/全身调度01/地图.json'
SURF={'F':(0.,False),'W':(0.,True),'U':(1.25,False),'D':(-1.25,False),'DW':(-2.25,True)}
VARIANTS=('base','xyz')


def mu(x):return .24 if 2.1<=x<3.7 else 1.


def good(rows):
    if len(rows)!=26:return False
    t=rows[0][0]
    return all(len(s)==5 and s[0]==t+20*i and s[1]==s[0]-5 and math.hypot(*s[2:])<=.05
               for i,s in enumerate(rows))


def rooms():
    require(sha(HISTORY)==d.MAPS,'source')
    used={footprint(v['size'],v['boxes']) for v in load(HISTORY).values()}
    require(len(used)==60,'archive')
    layouts=[
       ('P81','档案修复间','围绕中央除湿台回到前门',[7,6],[1.2,1.2],[[5.6,1.2],[5.4,4.6],[1.2,4.6]],
         [[2.4,2.5,4.4,3.6,1.45],[0,2.6,.3,3.9,2.2],[6.4,2.2,7,3.4,1.75]]),
       ('P82','冷却循环间','双排错位水箱形成折返通道',[8,7],[1.2,3.4],[[6.6,2.2],[5.4,5.8],[2.4,5.4]],
         [[2.6,0,3.4,2.4,1.6],[4.4,3.6,5.2,4.6,1.7],[1.8,6.5,3,7,1.8],[7.2,3.5,8,4.3,2.]]),
       ('P83','零件封装线','从两侧料台之间折入中央通道',[7,7],[1.2,5.6],[[5.8,5.2],[3.6,1.4],[1.2,3.6]],
         [[2.4,2.6,3.2,4.6,1.55],[4.8,3,6.2,3.8,1.85],[0,.2,1.8,1.6,1.25],[4.5,6.4,6.5,7,1.6]]),
       ('P84','传送带检修室','绕过折角传送机检查南北机位',[8,6],[1.4,1.4],[[4.6,1.2],[6.6,4.4],[1.4,4.8]],
         [[2.4,2.6,5.4,3.2,1.6],[4.6,3.2,5.3,4.2,1.4],[6.3,0,8,1.1,1.7],[0,2.2,.4,4.3,1.9]])]
    result={}
    for site,label,challenge,size,start,points,boxes in layouts:
        k=footprint(size,boxes)
        require(k not in used,'duplicate')
        used.add(k)
        item=dict(id=site,name=label,label=label,family='留出',challenge=challenge,size=size,
                  start=start,points=points,boxes=boxes,hash=k)
        counts,tasks=sim.gc.plan(item)
        points=[start]+[v[1] for v in tasks if not v[3]]
        require(len(tasks)==sum(counts)+3 and len(tasks)<=48 and math.dist(points[-1],start)<1e-8
                and all(clear(item,x,y) for x,y in zip(points,points[1:])),'geometry')
        result[site]=item
    return result


def matrix(layouts):
    return [(site,surface,model,rule) for surface in SURF for site in layouts
            for model in ('sr9','fit1') for rule in VARIANTS]


def freeze(dest):
    layouts=rooms()
    dest.mkdir()
    sim.write(dest/'留出布局.json',layouts)
    files=[Path(__file__),EVID/'plan.md']+[Path(x.__file__) for x in
           [d,d.proof,spin,sim,grade,hold_plant,d.ramp,sys.modules['s2r_dispatch.audit']]]
    sim.write(dest/'冻结.json',dict(input=sha(HISTORY),layout=sha(dest/'留出布局.json'),
        grid=matrix(layouts),surfaces=SURF,strip=[2.1,3.7,.24],gyro=['xyz',.05,26,20,5],
        mode='hybrid',sources={str(p.relative_to(ROOT)):sha(p) for p in files}))


def verify(dest):
    design=load(dest/'冻结.json')
    for rel,h in design['sources'].items():require(sha(ROOT/rel)==h,rel)
    old=load(dest/'留出布局.json')
    require(sha(dest/'留出布局.json')==design['layout'] and old==rooms(),'frozen geometry')
    require([tuple(a) for a in design['grid']]==matrix(old),'matrix')
    return old


def physical(w,plant,surface,model):
    slope,band=SURF[surface]
    n,origin=grade.plane({'size':[float(plant.origin[0]),0]},slope)
    floor=w.data.geom_xmat[0].reshape(3,3)[:,2].copy()
    require(np.allclose(floor,n,atol=1.e-12) and np.array_equal(plant.origin,origin)
            and np.array_equal(w.data.geom_xpos[0],origin) and plant.band==band,'surface normal')
    require(w.model.opt.timestep==.0005 and w.period==40 and
            list(w.delay[-4:])==[11 if model=='fit1' else 0]*4,'solver timing')
    return dict(surface=surface,normal=floor.tolist(),origin=plant.origin.tolist(),angle=slope,strip=band,
               delay_substeps=w.delay.tolist(),wheel_radius=float(w.model.geom_size[plant.ids[0],0]))


def one(job):
    dest,layout,site,surface,model,rule=job
    base=dest/surface/rule
    history=deque(maxlen=26);sensors=[];gates=[]
    setup=sim.setup
    actual=mj.mj_step
    ctx={}
    blocks=[];i=0
    def observe(model,data):
        nonlocal i
        actual(model,data)
        if i%40000==0:blocks.append(np.empty((40000,13)))
        row=blocks[-1][i%40000]
        row[:7]=data.qpos[:7]
        row[7:]=data.qvel[:6]
        i+=1

    def create(scene,tag,dynamics):
        require(tag=='flat' and model==dynamics,'caller')
        w,p=setup(scene,surface,dynamics)
        ctx.update(plant=p,meta=physical(w,p,surface,model))
        return w,p

    class Instrument(sim.Sensors):
        def update(self,t,w,m,*args):
            row=(t,t-5,*map(float,w.aged[0]))
            history.append(row);sensors.append(row)
            return super().update(t,w,m,*args)

    class Gate(sim.Safety):
        def observe(self,t,*args):
            super().observe(t,*args)
            prev=self.stop
            check=good(history)
            if rule=='xyz' and not check:
                self.stop=False
                self.since=self.good_since=None
                self.clearance=False
            gates.append((t,prev,check,self.stop))

    with ExitStack() as stack:
        stack.enter_context(patch.dict(sim.gc.EXTRA,SURF))
        for module,k,v in [(hold_plant,'mu',mu),(grade,'mu',mu),(sim,'setup',create),
                    (sim,'Safety',Gate),(sim,'Sensors',Instrument),(mj,'mj_step',observe)]:
            stack.enter_context(patch.object(module,k,v))
        result=d.simulate((base,site,layout,model,'hybrid','normal'))
    folder=base/result['folder']
    archive=folder/result['name']
    log=load(archive/'review.json')
    p=ctx['plant']
    with np.load(archive/'trace.npz') as a:
        q=np.vstack((a['warm'],a['plant'][:,:13]))
    full=np.concatenate(blocks)[:i]
    require(i==len(q)*40 and np.array_equal(q,full[39::40]),'integration clock')
    sensors=np.asarray(sensors)
    anchor=(sensors[:,0].astype(int)+3200)*2-1
    require(np.array_equal(sensors[:,2:],full[anchor-10,10:13]),'sensor lag')
    saved={}
    for e in log['events']:
        t=e['ms']
        size=1001 if e['status'] in ('STEP_DONE','COMPLETED') else 5001 if 'RESUME' in e['effects'] else 0
        if size:
            j=(t+3200)*2
            saved['ms_'+str(t)]=full[j-size:j]
    with (folder/'evidence.npz').open('xb') as f:
        np.savez_compressed(f,gyro=sensors,gate=gates,friction=p.mu,wheel_x=p.x,**saved)
    info=dict(site=site,surface=surface,dynamics=model,rule=rule,clock_ms=i//2-3200,
              case_sha=sha(folder/'case.json'),meta=ctx['meta'],observations=sha(folder/'evidence.npz'))
    sim.write(folder/'物理.json',info)
    print('GROUND',site,surface,model,rule,result['end'],result['acks'],info['clock_ms'],flush=True)
    return info


def run(dest):
    d.offline()
    scenes=verify(dest)
    for s in SURF:
        (dest/s).mkdir()
        for r in VARIANTS:(dest/s/r).mkdir()
    jobs=[(dest,scenes[site],site,surface,model,rule) for site,surface,model,rule in matrix(scenes)]
    with ProcessPoolExecutor(8) as pool:records=list(pool.map(one,jobs))
    sim.write(dest/'运行.json',records)


if __name__=='__main__':
    d.offline()
    {'freeze':freeze,'run':run}[sys.argv[1]](Path(sys.argv[2]))
