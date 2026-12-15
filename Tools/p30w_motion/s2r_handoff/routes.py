"""Couple three zero-command hold rules to the same offline asynchronous simulation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from s2r_async import route,ground as g,ground_stress,preflight
from s2r_dispatch import proof
from s2r_dispatch.collate import load,sha,write,require
from . import brake

TEST=g.ROOT/'unit_tests/task_p30w_s2r_handoff/main'


def jobs():
    for event,surfaces,sites in [('normal',('DW','F','W','U','D'),('P81','P82','P83','P84')),
                                 ('normal',('SDW',),('P81','P84')),('gpt',('D','DW'),('P81','P84'))]:
        for surface in surfaces:
            for site in sites:
                for model in g.d.DYNAMICS:
                    for rule in brake.MODES:
                        yield site,surface,model,rule,event


def run(job):
    root,cam,site,surface,model,rule,event=job
    folder=root/surface/rule
    sim=g.sim
    setup=sim.setup
    mj_step=g.mj.mj_step
    points=[]
    steps=0
    clock=[]
    agent=brake.Brake(rule)
    ctx={}

    def create(scene,tag,dynamics):
        require(tag=='flat' and dynamics==model,'plant selection')
        w,p=setup(scene,surface,model)
        ctx.update(plant=p,meta=g.physical(w,p,surface,model))
        actor=w.actor.step

        def act(omega,down,q,v,cmd):
            t=len(clock)*20-3200
            before=actor(omega,down,q,v,cmd)
            after=before if t< -1600 else agent.apply(cmd,q[-4:],v[-4:],before)
            if (np.max(abs(cmd))>1.e-10 or t< -1600 or rule=='base'):
                require(np.array_equal(before,after),'unrelated target')
            require(np.array_equal(before[:-4],after[:-4]),'leg target')
            clock.append((t,*q[-4:],*v[-4:],before[-1,4],agent.progress,
                          float(np.max(abs(after[-4:,0]-q[-4:]))) if agent.progress else 0.))
            return after

        w.actor.step=act
        return w,p

    def sample(m,d):
        nonlocal steps
        mj_step(m,d)
        if steps%40000==0:points.append(np.empty((40000,13)))
        row=points[-1][steps%40000]
        row[:7]=d.qpos[:7]
        row[7:]=d.qvel[:6]
        steps+=1

    with ExitStack() as context:
        if surface=='SDW':context.enter_context(ground_stress.experiment())
        context.enter_context(patch.dict(sim.gc.EXTRA,g.SURF))
        for obj,field,x in [(g.hold_plant,'mu',g.mu),(g.grade,'mu',g.mu),(proof,'Graph',preflight.Startup),
                            (sim,'setup',create),(g.mj,'mj_step',sample)]:
            context.enter_context(patch.object(obj,field,x))
        rec=route.run((folder,cam,root/'地图.json',site,model,'goal',event))
    f=folder/rec['folder']
    base=f/rec['name']
    review=load(base/'review.json')
    full=np.concatenate(points)[:steps]
    with np.load(base/'trace.npz') as z:
        end=np.vstack([z['warm'],z['plant'][:,:13]])
    require(steps==40*len(end) and np.array_equal(full[39::40],end),'integration clock')
    with np.load(f/'async.npz') as a:
        require(np.array_equal(full[29::40,10:13],a['gyro'][:,2:]),'gyro')
    data={}
    for ev in review['events']:
        t=ev['ms']
        size=1001 if ev['status'] in ('STEP_DONE','COMPLETED') else 5001 if 'RESUME' in ev['effects'] else 0
        if size:
            stop=(t+3200)*2
            data['ms_'+str(t)]=full[stop-size:stop]
    p=ctx['plant']
    block=full.reshape(-1,40,13)
    with (f/'hold.npz').open('xb') as h:
        np.savez_compressed(h,clock=clock,mu=p.mu,x=p.x,
            peak_xy=np.hypot(block[:,:,7],block[:,:,8]).max(1),
            peak_spin=np.linalg.norm(block[:,:,10:13],axis=2).max(1),
            max_tilt=np.rad2deg(np.arccos(np.clip(1-2*np.sum(block[:,:,4:6]**2,axis=2),-1,1))).max(1),**data)
    result=dict(**rec,rule=rule,surface=surface,meta=ctx['meta'],proof_sha=sha(f/'hold.npz'))
    write(f/'result.json',result)
    print(site,model,event,surface,rule,rec['end'],rec['ms'],flush=True)
    return result


def main(source,cam,out,workers):
    g.d.offline()
    layout=g.verify(source)
    route.original(cam)
    grid=list(jobs())
    require(len(set(grid))==len(grid)==156,'grid')
    out.mkdir()
    write(out/'地图.json',layout)
    files=[Path(__file__),TEST/'plan.md']+[Path(k.__file__) for k in
           (brake,route,g,ground_stress,preflight,g.d,g.d.ramp,proof,g.sim,g.hold_plant)]
    write(out/'冻结.json',dict(grid=grid,source=sha(source/'冻结.json'),costs=route.MANIFEST,
          layout=sha(out/'地图.json'),files={str(p.relative_to(g.ROOT)):sha(p) for p in files},
          profile=route.PROFILES['goal'],activate_ms=-1600,base=g.SURF,sdw=[-2.25,1.4,3,.24]))
    for site,surface,model,rule,event in grid:
        (out/surface/rule).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        res=list(pool.map(run,[(out,cam,*v) for v in grid]))
    write(out/'运行.json',res)


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
