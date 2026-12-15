"""Offline perturbation of initial parked heading. No turn instruction, no scene clock in setup."""
from pathlib import Path
from math import atan2,cos,sin,dist
from unittest.mock import patch
import sys,numpy as np
from . import phase,study,pipeline
from .study import runs,HERE,require,sha
PLAN=HERE.parent/'dock/plan.md'


def bearing(start,next_point):
    require(dist(start,next_point)>.05,'initial leg')
    return atan2(next_point[1]-start[1],next_point[0]-start[0])


def design():
    cfg,model=phase.design()
    keys=cfg['jobs'].copy()
    initial={}
    for site,item in cfg['closures'].items():
        if not item['legs']:continue
        initial[site]=bearing(cfg['home'],item['legs'][0][0])
        for k in ('avoid_left','avoid_right'):keys.append([site,k,'lookout'])
    require(len(keys)==80 and len(initial)==16,'sites')
    return dict(cfg,initial=initial,layout='dock',jobs=keys,dock_plan=sha(PLAN),dock_source=sha(Path(__file__))),model


def job(args):
    dest,model,cfg,s,k,a=args
    initial=cfg['initial'][s]
    sim=runs.sim
    raw=sim.setup
    hits=[]
    def setup(*params):
        w,p=raw(*params)
        q=w.data.qpos
        require(np.allclose(q[:2],cfg['home']) and abs(sim.gc.heading(q))<1e-7,'home')
        rotation=np.array([cos(initial/2),0.,0.,sin(initial/2)])
        ref=q[3:7].copy()
        runs.MJ.mju_mulQuat(q[3:7],rotation,ref)
        runs.MJ.mj_forward(w.model,w.data)
        require(abs(sim.gc.heading(q)-initial)<1e-7,'orientation')
        hits.append(initial)
        return w,p
    with patch.object(sim,'setup',setup):v=study.job(args)
    require(hits==[initial],'setup once')
    return v


if __name__=='__main__':
    cfg,model=design()
    if sys.argv[1]=='run':
        with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
            runs.launch(Path(sys.argv[2]),20)
    elif sys.argv[1]=='check':
        with patch.object(study,'design',lambda:(cfg,model)):
            pipeline.collect(Path(sys.argv[2]),Path(sys.argv[3]),12)
    else:raise ValueError('offline only')
