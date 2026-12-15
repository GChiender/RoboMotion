"""Frozen long transition comparison on two development layouts, offline only."""
SITES=('U801','U812')
KINDS=('avoid_right','avoid_clear','avoid_left')

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
from s2r_coasting import trial,blend
from . import experiment as ex
from .experiment import write,load,require,sha

DESIGN='7028e81a8d9155177fca49b4d9ae1149f4872822de4a5298153d8bb8ee20c73c'
BLEND='4d927b81e09489534a27d971c849863371b44baf96e8bfab865e80bb5e91be19'
OLD='d2bc08e962ba40e11d8c57252f481ee6e4e167bd5033b16e9355ce0b84017381'


def selected(jobs):
    group=[j for j in jobs if j[2] in SITES and j[:2]==['standard','medium']]
    scope={('standard','medium',s,k,'lookout') for s in SITES for k in KINDS}
    if len(group)!=6 or set(map(tuple,group))!=scope:raise ValueError('unexpected scope')
    return group


def inputs():
    baseline=ex.HERE/'三维/设计.json'
    pick=trial.HERE/'切换选择.json'
    require(sha(pick)==OLD and load(pick)['mode']=='long' and sha(Path(blend.__file__))==BLEND
            and blend.LENGTH['long']==12 and sha(baseline)==DESIGN,'historical design')
    design=load(baseline)
    require(design['inputs']==ex.pins() and design['device'] is False,'source')
    return design['cases']['standard'],selected(design['jobs'])


def run(args):
    root,model,d,j=args
    original=trial.sim.setup
    history=[]
    def setup(*a,**k):
        w,p=original(*a,**k)
        blend.attach(w,blend.LENGTH['long'],history)
        return w,p
    with patch.object(trial.sim,'setup',setup):
        record=ex.run(args)
    require(len(history)>0,'missing integration')
    target=ex.folder(root,j)/j[3]/j[4]/(j[2]+'-raw.npz')
    with target.open('xb') as fh:np.savez_compressed(fh,leg=np.asarray(history))
    print('long',j[2:4],len(history),record['record']['record']['trace'][:12],flush=True)
    return dict(raw=sha(target),result=record)


def launch(root,workers):
    require(1<=workers<=6 and root.name=='三维','workers or root')
    d,jobs=inputs()
    root.mkdir()
    write(root/'设计.json',dict(prior=DESIGN,mode='long',ticks=12,blend=BLEND,jobs=jobs,device=False))
    model=ex.study.model()
    for j in jobs:
        folder=ex.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not folder.exists():ex.study.runs.e.previous.sim.tx.prepare(folder,d['cfg']['maps'])
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(run,[(root,model,d,j) for j in jobs]))
    require(inputs()==(d,jobs),'changed')
    write(root/'回执.json',rows)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
