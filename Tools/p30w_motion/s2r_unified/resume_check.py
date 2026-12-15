"""Extra paired jobs with the graph/actuator handoff observed explicitly."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import check,run,resume,audit,long_check,expand
from .audit import require,save
def setup(s,k):return long_check.base_setup(s,{'pauseR':'releaseR','pauseC':'clean'}[k])

def score(root,s,k):
    require((s,k) in expand.ALL,'unregistered')
    with expand.scope(s,k),resume.settings(),patch.object(audit,'registration',run.registration),\
            patch.multiple(check,setup=setup,periods=long_check.lagged):
        return audit.score(root,s,k)

def collect(args):
    root,s,k=args
    try:return score(*args)
    except Exception as exc:raise ValueError((s,k)) from exc

def gather(root,dest):
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(collect,[(root,*job) for job in expand.ALL]))
    dest.mkdir()
    for name,data in [('等帧',[r for r,c,v in rows]),('横穿',[c for r,c,v in rows]),('到站',[p for r,c,v in rows for p in v])]:
        save(dest,name,data)
        print(name,len(data),flush=True)
if __name__=='__main__':gather(*map(Path,sys.argv[1:]))
