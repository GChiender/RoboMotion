"""Rerun twelve complete clearview missions with the pre-existing 12-tick handoff only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from s2r_clearview import experiment as ex, grade
from s2r_coasting import trial, blend
from s2r_crossing import settle
from s2r_crossing.experiment import load, sha, write, require

SITES = ('U801','U812','U814','U822')
KINDS = ('avoid_right','avoid_clear','avoid_left')
ROOT = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_reentry/brake'
BASE = ex.HERE/'三维'
DESIGN = '6abcc7a0c66e10b4b76714b25543dca72406097baeebc7a4874135f8e442a3c9'
RECEIPT = '990e9642056936c307eae1fb6167ced8ec0645d15c4f1b25b4fe0c48981f75e2'
FAILURES = 'cb1bf0d9164768da59ebbe8f3650d817f365e3d831f870bd1897a82b8612f6c6'


def selected(jobs):
    scope={('standard','medium',s,k,'lookout') for s in SITES for k in KINDS}
    subset=[j for j in jobs if j[:2]==['standard','medium'] and j[2] in SITES]
    if len(subset)!=12 or set(map(tuple,subset))!=scope:
        raise ValueError('expected four complete standard triplets')
    return subset


def inputs():
    require(sha(BASE/'设计.json')==DESIGN and sha(BASE/'回执.json')==RECEIPT and
            sha(ex.HERE/'四项复核.json')==FAILURES,'previous matrix')
    previous=load(BASE/'设计.json')
    require(previous==grade.plan('matrix') and previous['device'] is False,'matrix plan')
    pick=trial.HERE/'切换选择.json'
    require(sha(pick)==settle.OLD and load(pick)['mode']=='long'
            and sha(Path(blend.__file__))==settle.BLEND and blend.LENGTH['long']==12,'fixed transition')
    jobs=selected(previous['jobs'])
    spec=dict(prior=DESIGN,receipt=RECEIPT,failures=FAILURES,mode='long',ticks=12,
              blend=settle.BLEND,jobs=jobs,device=False,script=sha(Path(__file__)),
              plan=sha(ROOT/'plan.md'),source=sha(Path(ex.__file__)))
    return previous['cases']['standard'],spec


def run(args):
    root,model,d,j=args
    original=trial.sim.setup
    history=[]
    def setup(*a,**kw):
        w,p=original(*a,**kw)
        blend.attach(w,12,history)
        return w,p
    with patch.object(trial.sim,'setup',setup):
        record=ex.run(args)
    require(len(history)>160,'no post-warmup leg targets')
    target=ex.old.folder(root,j)/j[3]/j[4]/(j[2]+'-raw.npz')
    with target.open('xb') as fh:
        np.savez_compressed(fh,leg=np.asarray(history))
    print('long',j[2:4],len(history),record['record']['record']['trace'][:12],flush=True)
    return dict(raw=sha(target),result=record)


def launch(root,workers):
    require(1<=workers<=5 and root.name=='三维' and not root.exists(),'worker count or destination')
    d,spec=inputs()
    root.mkdir()
    write(root/'设计.json',spec)
    model=ex.study.model()
    for j in spec['jobs']:
        path=ex.old.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not path.exists():
            ex.study.runs.e.previous.sim.tx.prepare(path,d['cfg']['maps'])
    with ProcessPoolExecutor(workers) as pool:
        records=list(pool.map(run,[(root,model,d,j) for j in spec['jobs']]))
    require(inputs()==(d,spec),'input changed')
    write(root/'回执.json',records)


if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]))
