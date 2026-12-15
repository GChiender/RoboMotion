"""Additional fully paired development arm. Only the already-observed pose changes the limit."""
from pathlib import Path
from math import hypot,isfinite
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys
from . import study,audit
from .study import runs,sha,load,require,HERE


def slow(q,start,cmd):
    if len(cmd)!=3 or not all(map(isfinite,(*q[:2],*start,*cmd))):raise ValueError('command')
    if list(start)!=[1.2,4.] or hypot(q[0]-1.2,q[1]-4.)>.400000000001:return cmd
    v=hypot(*cmd[:2])
    if v<=.06:return cmd
    return [cmd[0]*(.06/v),cmd[1]*(.06/v),cmd[2]]


def active():
    lib=runs.sim.gc.variant
    prior=lib.adjust
    def adjust(mode,pose,goal,h,start,cmd):
        return slow(pose,start,prior(mode,pose,goal,h,start,cmd))
    return patch.object(lib,'adjust',adjust)


def design():
    cfg,model=study.design()
    jobs=[k for k in cfg['jobs'] if int(k[0][1:])>=517 and (k[1]=='direct_clear' or k[1].endswith('W'))]
    require(len(jobs)==80 and all(not cfg['closures'][s]['legs'] for s,_,_ in jobs),'scope')
    return dict(cfg,jobs=jobs,crawl=sha(Path(__file__)),rate_plan=sha(HERE/'慢行计划.md'),rejected=[],layout='crawl'),model


def job(args):
    with active():return study.job(args)


def launch(dest,n):
    cfg,model=design()
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(dest,n)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
