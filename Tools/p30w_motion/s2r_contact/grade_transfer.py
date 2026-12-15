"""Single prespecified out-of-model sensitivity test of the two fixed controllers on fit1."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
import mujoco as mj
from s2r_recheck.grade import Probe,mu,wall
from .grade import gc,ROOT,require,sha,write,simulate
from .grade_audit import evidence,read
from .transfer import set_spin

SOURCE='c86f0dbb9f7cb872fc6b2e8bc73dc731d177f7ffea44dacd49e8d7595346b4b4'
FROZEN='49deb1414f26d2a458b83f1d97fd9b7c7ad26c5f847216cb2b8b35b7f2a0a5d8'
PARAM=[1.,.015,.05,.45,5.5]
PLAN=ROOT/'unit_tests/task_p30w_s2r_contact/grade/transfer/plan.md'


def configure(w):
    m=w.model
    wheels=w.vi[-4:]
    fields=('dof_armature','dof_damping','dof_frictionloss')
    before=[getattr(m,k).copy() for k in fields]
    require(all((x[wheels]==v).all() for x,v in zip(before,(0,1,0))),'non-stock wheels')
    pose=w.data.qpos.copy()
    set_spin(m,PARAM) # invokes mj_setConst using independent MjData
    mj.mj_forward(m,w.data)
    np.testing.assert_array_equal(pose,w.data.qpos)
    for name,x,expected in zip(fields,before,PARAM[1:4]):
        x[wheels]=expected
        np.testing.assert_array_equal(getattr(m,name),x)
    gains=m.actuator_gainprm[w.ai[-4:],0]
    require((gains==1.).all(),'actuator gain')
    w.delay=w.delay.copy()
    w.delay[-4:]=11
    return dict(armature=m.dof_armature[wheels].tolist(),damping=m.dof_damping[wheels].tolist(),
          dry=m.dof_frictionloss[wheels].tolist(),gain=gains.tolist(),delay_ticks=w.delay.tolist(),
          pose=pose.tolist(),initial_velocity=w.data.qvel.tolist())


def split(mit,old):
    first=mit.copy()
    first[:4]=old[:4]
    first[-4:]=old[-4:]
    mid=mit.copy()
    mid[-4:]=old[-4:]
    return [(first,0,8),(mid,8,11),(mit,11,40)]


class Lagged(Probe):
    # Physical substeps mirror grade.Probe; the wheel active command changes at substep 11.
    def step(self,w,cmd):
        # rooms.integrate with per-wheel spatial material updates before forward dynamics.
        d,m=w.data,w.model
        require(w.period==40 and m.opt.timestep==.0005 and list(w.delay)==[8]*4+[0]*8+[11]*4,'timing')
        if w.previous is None:
            w.aged=(d.qvel[3:6].copy(),w.gravity(),d.qpos[w.qi],d.qvel[w.vi])
        mit=w.actor.step(*w.aged,cmd)
        if w.previous is None:
            w.previous=mit.copy()
            w.previous[:,0]=w.actor.q0
            w.previous[:,1]=0.
        hit=None
        x=d.geom_xpos
        f=m.geom_friction
        for active,a,b in split(mit,w.previous):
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


def job(args):
    root,scene,e,kd=args
    sid,terrain,key=e['id'],e['terrain'],e['case']
    folder=root/key
    path=folder/sid
    ramp=gc.ramp
    cfg={}
    def setup(s,deg):
        w,xml=ramp(s,deg)
        cfg.update(configure(w))
        return w,xml
    with patch.object(gc,'Probe',Lagged),patch.object(gc,'ramp',setup):
        native=simulate(scene,terrain,200,kd,folder,e['mark'])
    with np.load(path.with_suffix('.npz')) as z:
        move=np.max(np.abs(z['command']),axis=1)>1e-10
        hold=np.maximum.accumulate(move)&~move
        evidence(z['command'],native,z['mit'],hold,kd)
    with path.with_suffix('.control.npz').open('xb') as out:
        np.savez_compressed(out,native=native,hold=hold)
    r=read(path.with_suffix('.json'))['result']
    print(key,sid,r['reason'],r['trigger_ms'],r['stop_ms'],r['accepted'],flush=True)
    return dict(case=key,id=sid,terrain=terrain,kd=kd,model=cfg,mark=e['mark'],
          files={p.name:sha(p) for p in folder.glob(sid+'.*')})


def run(fit,base,root):
    require(sha(fit)==SOURCE and read(fit)['models']['fit1']==PARAM,'fit1 input')
    require(sha(base/'frozen.json')==FROZEN and read(base/'frozen.json')['selected']==12,'controller')
    require(read(base/'check.json')['frozen']==FROZEN,'maps')
    root.mkdir()
    check=read(base/'check.json')['trials']
    p=read(base/'plan.json')
    scenes={s['id']:s for s in gc.unseen()[2:]}
    require(len(check)==32,'pair coverage')
    for e in check:
        require(e['cap']==200 and e['mark']==p['fixed'][e['terrain']+'_'+e['id']],'input lock')
        (root/e['case']).mkdir(exist_ok=True)
    code=[Path(__file__),PLAN,Path(__file__).with_name('transfer.py')]
    for k,h in p['scripts'].items():require(sha(ROOT/k)==h,'source mismatch')
    write(root/'plan.json',dict(model=SOURCE,frozen=FROZEN,cases=sha(base/'check.json'),fit1=PARAM,
         scripts={**p['scripts'],**{v.relative_to(ROOT).as_posix():sha(v) for v in code}}))
    with ProcessPoolExecutor(max_workers=8) as pool:
        out=list(pool.map(job,[(root,scenes[e['id']],e,e['kd']) for e in check]))
    write(root/'runs.json',out)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
