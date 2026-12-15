"""Bind the offline test inputs before observing panel outcomes."""
from .source import *
from s2r_endtour.atlas_agent import bindings
from .world import gc,setup
from s2r_mission import controller
import inspect,sys
from importlib.metadata import version
def freeze():
    deps=[Path(__file__).with_name(n+'.py') for n in ('lock','source','world','route','run','optic','optic_camera','optic_gate')]
    deps.extend([Path(inspect.getsourcefile(f)) for f in (setup,gc.approach,gc.variant.adjust,controller)])
    deps.extend([HERE/'plan.md',PRIOR/'三十类/布局.csv',PRIOR/'三十类/任务.csv',PRIOR.parent/'atlas/正式/预案.json',
        PRIOR.parent/'atlas/正式/几何.json',WEIGHTS])
    require(sha(WEIGHTS)==EXPECTED,'weights')
    return dict(inputs={str(f):sha(f) for f in deps},prior=PIN,adapter=bindings(),device=False,cloud=False,
        libraries={k:version(k) for k in ('mujoco','numpy','langgraph')},
        runs=[[arm,s,m] for arm in ('baseline','policy') for s in load() for m in MODES])
if __name__=='__main__':
    p=Path(sys.argv[1])
    if p.exists():require(json.loads(p.read_text())==freeze(),'freeze mismatch')
    else:put(p,freeze())
    print(sha(p))
