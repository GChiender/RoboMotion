"""Sensitivity study on isolated MuJoCo models in fresh child processes."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from . import experiment as e,rr_roll as rr
from .experiment import require,write,sha
SITES=tuple(f'N{i}' for i in range(411,419))
def task(args):
    out,model,cfg,key,arm=args
    original=e.sim.gc.ramp
    applied=[]
    def install(scene,slope):
        w,xml=original(scene,slope)
        pose=w.data.qpos.copy()
        rr.change(SimpleNamespace(world=w),w.model,'m57')
        w.data=mj.MjData(w.model)
        w.data.qpos[:]=pose
        mj.mj_forward(w.model,w.data)
        require(np.array_equal(w.data.qpos,pose),'initial')
        vi=w.vi[-4:]
        applied.append([w.model.dof_armature[vi].tolist(),w.model.dof_frictionloss[vi].tolist(),
                        w.model.dof_damping[vi].tolist(),w.model.opt.impratio,w.model.opt.cone])
        return w,xml
    with patch.object(e.sim.gc,'ramp',install):
        receipt=e.job(args)
    require(applied==[[[.018]*4,[1.5]*4,[1.]*4,3.,1]],'parameters')
    return dict(**receipt,physical=applied[0])

def plan(src):
    cfg,model=e.plan(src)
    cfg.update(jobs=[[k,a] for k in SITES for a in e.ARMS[:2]],
               stress='m57',params=list(rr.GRID['m57']),stress_sha={p.name:sha(p) for p in
               (Path(__file__),Path(rr.__file__),Path(rr.c.__file__),e.learn.HERE/'transfer.md')})
    return cfg,model
def launch(src,out,n):
    cfg,model=plan(src)
    out.mkdir()
    write(out/'验证前冻结.json',cfg)
    for arm in e.ARMS[:2]:e.previous.sim.tx.prepare(out/arm/'mask/alert',cfg['maps'])
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(task,[(out,model,cfg,*j) for j in cfg['jobs']]))
    write(out/'回执.json',results)
    print(len(results),'complete')
if __name__=='__main__':launch(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
