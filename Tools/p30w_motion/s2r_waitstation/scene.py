"""Run one environment per process. Sensor schedules are independent of the dispatch policy."""
from pathlib import Path
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
import inspect,sys
from s2r_station import contact as c,run
from s2r_station.run import G,require,load,sha
from s2r_jointloop import mission as core
from s2r_wheelhold import patrol as base,witness,witness_plant as plant
from . import timing,loop

HERE=base.HERE.parents[1]/'task_p30w_s2r_waitstation/main'
PREV='12c450fd4f92afb5eab23d6cb8b108f2051c5f491f0d980b918cec52952e552f'
ORIGINAL='3996a0041d7415406f65ba78a25283e26c0f5ab9f171faa7f7e1e3f4a48177f3'
DYNAMIC=base.DYNAMIC
SITES=base.SCHEDULE[DYNAMIC]
SPECIAL=('K603','K615')
# second station: fixture, contact schedule, simulated shaft power-off time, tachometer readout
CASES={'ok':('normal','ok',None,'clean'),
       'missing':('normal','one',None,'clean'),'old':('normal','old',None,'clean'),
       'copy':('normal','copy',None,'clean'),'late':('normal','late',None,'clean'),
       'trip':('stuck','trip',None,'clean'),'cut':('stuck','ok',0,'clean'),
       'retag':('stuck','ok',0,'retag')}

def roster():
    return [(k,s) for k in CASES for s in (SITES if k=='ok' else SPECIAL)]

def integrity():
    require(sha(base.HERE.parent/'SHA256SUMS')==PREV and sha(Path(core.__file__))==ORIGINAL,'parent')
    parent=inspect.getsource(core.trial)
    code=inspect.getsource(loop.trial)
    lines=code.splitlines(keepends=True)
    i=next(j for j,l in enumerate(lines) if l.startswith('            if inspect and last and inp is not None'))
    require(''.join(lines[:1]+lines[3:i]+lines[i+4:])==parent,'loop scope')
    return {p.name:sha(p) for p in [Path(__file__),Path(loop.__file__),Path(timing.__file__),
        Path(witness.__file__),Path(plant.__file__),Path(base.__file__),HERE/'plan.md']}

def plan(case,s):
    require((case,s) in roster(),'not a scheduled simulation')
    p,mode,_,_=base.design(DYNAMIC,s)
    p['station'].update(event=case,scenario=list(CASES[case]))
    p['window']=dict(first=timing.FIRST,last=timing.LAST,pins=integrity(),parent=PREV,device=False)
    return p,mode

@contextmanager
def sensors(case):
    fixture,signal,cut,corrupt=CASES[case]
    sets=[]
    def connect(s,source):
        guard,reader,logs,counts=witness.connect(s,source,plant.device(cut,corrupt))
        sets.append(counts)
        return guard,reader,logs
    with patch.dict(c.EVENTS,{case:(fixture,2,signal)}),patch.object(c.gate,'connect',connect):
        yield sets

def worker(args,*,case,mode):
    root,_,_,j=args
    b,s,k=j[:3]
    with sensors(case) as records,patch.object(core,'trial',loop.trial):
        import mujoco as mj
        grip=base.Friction(DYNAMIC)
        with patch.object(c.experiment.sim,'setup',grip.prepare),patch.object(mj,'mj_step',grip.step):
            entry=c.worker(args,mode=mode,event=case)
        entry['friction']=grip.record()
    counts,=records
    file=root/b/'medium'/k/'lookout'/(s+'-shaft.json')
    run.origin.write(file,counts)
    entry['shaft']=sha(file)
    return entry

def grade(folder,out,case,d):
    with sensors(case),patch.object(c.experiment,'program',partial(c.program,event=case)):
        run.assess(folder/G,out,1,d)

def single(root,case,s):
    d,mode=plan(case,s)
    folder=root/case/s
    folder.mkdir(parents=True)
    run.invoke(folder/G,1,d,partial(worker,mode=mode,case=case))
    grade(folder,folder/'核验',case,d)

if __name__=='__main__':single(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
