"""Pair the frozen 3D jobs with a second observation stage. No simulator truth reaches the veto."""
import sys
from unittest.mock import patch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from s2r_crossing import experiment as old,metrics,ledger
from s2r_crossing.experiment import sha,require,write,load,study
from . import veto
from .context import HERE

PIN='7028e81a8d9155177fca49b4d9ae1149f4872822de4a5298153d8bb8ee20c73c'
PREVIOUS=old.baseline.adapter
PILOT=['U801','U826','U812','U825']

def adapter():
    class Extra(PREVIOUS()):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.pre=veto.Observe()
        def tick(self,t,stopped,**kw):
            r=super().tick(t,stopped,**kw)
            resumed='RESUME' in r['effects'] and r['proof']=='relocalized'
            ok=self.pre.step(t,float(r['observation'][2]),bool(stopped),bool(r['clear_pair']),bool(r['valid_pair']),bool(resumed))
            r.update(original=r['permit'],initial_watch=self.pre.stage,initial_since=self.pre.since)
            r['permit']=r['permit'] and ok
            return r
    return Extra

def pins():
    return {p.name:sha(p) for p in (HERE/'plan.md',Path(__file__),Path(veto.__file__),Path(metrics.__file__),
        Path(old.__file__),Path(old.interlock.__file__))}

def config():
    f=old.HERE/'三维/设计.json'
    require(sha(f)==PIN,'previous design')
    c=load(f)
    require(c['inputs']==old.pins() and c['cases']==old.scenario(),'previous clock')
    return c

def run(args):
    with patch.object(old.baseline,'adapter',adapter):
        return old.run(args)

def launch(root,workers,cases,jobs,stage='pilot',extra=None):
    require(not root.exists() and len(set(map(tuple,jobs)))==len(jobs) and jobs and 1<=workers<=20,'new study')
    root.mkdir()
    design=dict(parent=PIN,cases=cases,jobs=jobs,inputs=pins(),stage=stage,device=False,extra=extra)
    write(root/'设计.json',design)
    model=study.model()
    for j in jobs:
        path=old.folder(root,j)/j[3]/j[4]/'mask/alert'
        if not path.exists():study.runs.e.previous.sim.tx.prepare(path,cases[j[0]]['cfg']['maps'])
    print('jobs',len(jobs),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        fs=[pool.submit(run,(root,model,cases[j[0]],j)) for j in jobs]
        for f in as_completed(fs):f.result()
        require(design['inputs']==pins(),'changed sources')
        write(root/'回执.json',[f.result() for f in fs])

def select(stage):
    c=config()
    if stage=='pilot':return c['cases'],[j for j in c['jobs'] if j[:2]==['standard','medium'] and j[2] in PILOT]
    if stage=='matrix':return c['cases'],[j for j in c['jobs'] if j[1] not in ('strip','normal')]
    raise ValueError(stage)

if __name__=='__main__':
    root,n,stage=sys.argv[1:]
    launch(Path(root),int(n),*select(stage),stage)
