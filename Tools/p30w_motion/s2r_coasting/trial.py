"""Sealed controls on the original SR9 agent loop. This module has no device transport."""
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_coast import study,proof
from s2r_coast.proof import sha,load,require,save,read
from s2r_watch.missions import sim
from . import taper
write=study.write
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coasting/main'
OLD=proof.OLD.parent/'余转与预警01'
PIN='271844eca0878c4c5deec778b23ae9c449a985c4465e38f35cbd41c11f3b1a68'
DEV=['S604','T702','T714']
TEST=['T'+str(n) for n in range(701,733) if 'T'+str(n) not in DEV]
CLEAR='avoid_clear'

def pinned():
    require(sha(OLD/'SHA256SUMS')==PIN,'parent')
    return {name:h for h,name in (line.split('  ',1) for line in (OLD/'SHA256SUMS').read_text().splitlines())}

def inputs():
    root=HERE.parents[2]
    return {f.relative_to(root).as_posix():sha(f) for f in
        [Path(__file__),Path(taper.__file__),HERE/'plan.md',Path(study.__file__),Path(study.prior.__file__),
         Path(study.pulse.__file__),Path(sim.gc.variant.__file__)]}

def control(mode,rule=taper.apply):
    if mode=='base':return nullcontext()
    prior=sim.gc.variant.adjust
    def adjust(tag,pose,goal,h,start,cmd):
        return rule(mode,pose,goal,h,prior(tag,pose,goal,h,start,cmd))
    return patch.object(sim.gc.variant,'adjust',adjust)

def config(key):
    hashes=pinned()
    rel={'S':'回放/standard/设计.json','T':'新图/pulse/设计.json'}[key]
    require(sha(OLD/rel)==hashes[rel],'baseline')
    return load(OLD/rel)

def selection():
    return load(HERE/'选择.json')['mode']

def setup(stage):
    if stage=='dev':
        return {k:config(k) for k in 'ST'},[(s,mode,CLEAR) for s in DEV for mode in taper.LIMITS]
    if stage=='test':
        return {'T':config('T')},[(s,selection(),CLEAR) for s in TEST]
    raise ValueError(stage)

def run(args):
    root,cfg,model,t=args
    site,mode,kind=t
    work=root/site[0]/mode
    with control(mode):
        rec=study.timed((work,model,cfg,site,kind,'lookout'))
    print('DONE',site,mode,kind,rec['record']['trace'][:8],flush=True)
    return rec

def launch(out,cfgs,tasks,n,extra=None):
    require(len(set(tasks))==len(tasks) and 1<=n<=20,'tasks')
    model=study.model()
    out.mkdir()
    write(out/'设计.json',dict(inputs=inputs(),extra=extra,device=False,parent=PIN,tasks=tasks,plans=cfgs))
    for site,mode,kind in tasks:
        cfg=cfgs[site[0]]
        require([site,kind,'lookout'] in cfg['jobs'],'unknown mission')
        p=out/site[0]/mode/kind/'lookout/mask/alert'
        if not p.exists():study.runs.e.previous.sim.tx.prepare(p,cfg['maps'])
    with ProcessPoolExecutor(n) as pool:
        jobs=[pool.submit(run,(out,cfgs[t[0][0]],model,t)) for t in tasks]
        for result in as_completed(jobs):result.result()
        write(out/'回执.json',[j.result() for j in jobs])
    require(inputs()==load(out/'设计.json')['inputs'],'producer changed')

if __name__=='__main__':
    out,name,n=sys.argv[1:4]
    launch(Path(out),*setup(name),int(n))
