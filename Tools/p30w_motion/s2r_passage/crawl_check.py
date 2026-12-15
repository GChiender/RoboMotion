"""Replay the slow request cap from observations in the closed-loop evidence and compare to empty."""
from pathlib import Path
import sys
from unittest.mock import patch
from s2r_passage import audit,crawl,pipeline,study
from .study import require,sha,load


def verify(task):
    with crawl.active():
        groups=audit.one(task)
    r,=groups[0]
    r.update(route='crawl')
    return groups


def launch(root,out,n):
    cfg,model=crawl.design()
    require(len(cfg['jobs'])==80,'coverage')
    with patch.object(pipeline,'one',verify),patch.object(study,'design',lambda:(cfg,model)):
        pipeline.collect(root,out,n)


if __name__=='__main__':launch(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
