"""Full MuJoCo run; schedules are independent arguments, never passed to the decision function."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_station import contact as c
from s2r_station.run import G,HERE as BASE,sha,load,require,invoke,assess,origin
from . import witness,witness_plant

HERE=BASE.parents[1]/'task_p30w_s2r_wheelhold/witness'
SETUPS={'normal':('ok',None),'power':('common',0)}

def plan(mode,case):
    event,cut=SETUPS[case]
    result=c.spec(mode,event)
    result['counter']=dict(cut_ms=cut,location=2,sources={f.name:sha(f) for f in (
        Path(__file__),Path(witness.__file__),Path(witness_plant.__file__),HERE/'plan.md')})
    return result

def work(args,*,mode,event,cut):
    root,_,_,job=args
    b,site,k=job[:3]
    observations=[]
    def build(location,source):
        guard,reader,logs,counts=witness.connect(location,source,witness_plant.device(cut))
        observations.append(counts)
        return guard,reader,logs
    with patch.object(c.gate,'connect',build):
        result=c.worker(args,mode=mode,event=event)
    observed,=observations
    path=root/b/'medium'/k/'lookout'/(site+'-shaft.json')
    origin.write(path,observed)
    result['shaft']=sha(path)
    return result

def run(base,mode,case):
    event,cut=SETUPS[case]
    out=base/case/mode
    out.mkdir(exist_ok=False,parents=True)
    invoke(out/G,2,plan(mode,case),partial(work,mode=mode,event=event,cut=cut))
    score(base,mode,case)
    
def score(base,mode,case):
    event,_=SETUPS[case]
    dest=base/case/mode
    with patch.object(c.experiment,'program',partial(c.program,event=event)):
        assess(dest/G,dest/'核验',2,plan(mode,case))

if __name__=='__main__':
    action,base,mode,case=sys.argv[1:]
    {'run':run,'score':score}[action](Path(base),mode,case)
