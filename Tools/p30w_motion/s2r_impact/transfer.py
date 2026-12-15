"""Full-route stress check on two frozen model variants with common real-record provenance."""
from types import SimpleNamespace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from . import run,axle_core,axle_rank
from .run import e,sim,MJ,require,sha,write,HERE

def design():
    cfg,model=run.design()
    src=HERE.parent/'axle/正式'
    require('a54' in axle_rank.verify(src) and e.receipts.read(src/'冻结.json')['winner']=='a54','contact winner')
    cfg.update(stress={p.name:sha(p) for p in (src/'冻结.json',HERE/'contact.md',Path(__file__),Path(axle_core.__file__))},
        jobs=[[s,k,a] for s,k,a in cfg['jobs'] if k in ('lead','sudden') and a in ('wide','slow')])
    return cfg,model

def job(args):
    dest,model,cfg,s,k,a,profile=args
    require([s,k,a] in cfg['jobs'] and profile in ('m57','a54'),'unknown stress')
    ramp=sim.gc.ramp
    measured=[]
    def change(layout,slope):
        w,xml=ramp(layout,slope)
        q=w.data.qpos.copy()
        eng=SimpleNamespace(world=w)
        depth=axle_core.change(eng,w.model,profile)
        w.data=MJ.MjData(w.model)
        w.data.qpos[:]=q
        MJ.mj_forward(w.model,w.data)
        vi=w.vi[-4:]
        ids=[0]+[w.model.geom(l+'_foot_0').id for l in ('FL','FR','RL','RR')]
        measured.append([w.model.geom_solref[ids,0].tolist(),w.model.dof_armature[vi].tolist(),
            w.model.dof_frictionloss[vi].tolist(),w.model.opt.impratio,depth])
        require(np.array_equal(w.data.qpos,q),'pose')
        return w,xml
    with patch.object(sim.gc,'ramp',change):
        rec=run.job((dest,model,cfg,s,k,a))
    require(measured==[[[.005 if profile=='m57' else .01]*5,[.018]*4,[1.5]*4,3.,.003]],'physics '+str(measured))
    return dict(rec,profile=profile,applied=measured[0])

def launch(out,n):
    cfg,model=design()
    out.mkdir()
    jobs=[]
    for profile in ('m57','a54'):
        dest=out/profile
        dest.mkdir()
        write(dest/'设计.json',cfg)
        for s,k,a in cfg['jobs']:
            folder=dest/k/a/'mask/alert'
            if not folder.exists():e.previous.sim.tx.prepare(folder,cfg['maps'])
            jobs.append((dest,model,cfg,s,k,a,profile))
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(job,jobs))
    for profile in ('m57','a54'):
        write(out/profile/'回执.json',[r for r in rows if r['profile']==profile])
    print('stress',len(rows))

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
