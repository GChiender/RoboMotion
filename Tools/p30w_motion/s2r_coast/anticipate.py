"""Matched explorations using the frozen predictive guard from the recovery tests."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_recovery import stop_hold
from . import study,novel
from .study import prior,age,HERE,sha,require,OLD,load

def configure(kind):
    if kind=='new':
        cfg=novel.configure('pulse')
    else:
        cfg=study.schedule(kind)
        if kind=='buffer':
            jobs=load(OLD/'宽带/设计.json')['jobs']
            cfg['jobs']=[r for r in jobs if r[0] in ('S617','S620','S629')]
    pin={f.name:sha(f) for f in (Path(__file__),Path(stop_hold.__file__),HERE/'提前计划.md')}
    require(len(cfg['jobs'])==dict(standard=5,buffer=21,new=32)[kind],'coverage')
    return dict(cfg,keeper='predict',anticipate=pin)

def active(ms,sync):
    require(ms==100 and sync is True,'timing')
    return stop_hold.controller()

def job(args):
    with patch.object(age,'delayed',active):
        return prior.job(args)

def launch(root,kind,n):
    cfg=configure(kind)
    model=study.model()
    runs=study.runs
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(root,n)

if __name__=='__main__':launch(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
