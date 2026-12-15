"""K632 fault at the same clock, 6 distinct, pre-existing simulation routes."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_crossdepth import common_run,common_extend
from s2r_crossdepth.common import Freeze, Gate
from s2r_newaisle.texture_run import digest,roster,require
from .fault import SITES,ARMS,PairGate

LABEL={'original':'total_old','legacy':'total_guard','protected':'total_guard','healthy':'clean_guard'}

def worker(args,*,mode,arm):
    rear={}
    class Capture(Freeze):
        def frame(self,name,t,x):
            v=super().frame(name,t,x)
            if name=='rear':rear[6+t//100]=common_run.digest(v)
            return v
    candidate=partial(PairGate,rear) if arm in ('protected','healthy') else Gate
    with patch.object(common_run,'Freeze',Capture),patch.object(common_run,'Gate',candidate):
        return common_extend.record(args,mode=mode,job=LABEL[arm])

def run(root,site,arm):
    from s2r_waitstation import scene
    require(site in SITES and arm in ARMS,'pre-registered simulations only')
    spec,mode=scene.plan('ok',site)
    require(spec['device'] is False,'simulation only')
    folder=root/site/arm
    folder.mkdir(parents=True)
    scene.run.invoke(folder/scene.G,1,spec,partial(worker,mode=mode,arm=arm))
    source,=[x for x in roster() if x['site']==site]
    require(digest(folder/scene.G/'设计.json')==source['design'],'original design')
    print('DONE',site,arm,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
