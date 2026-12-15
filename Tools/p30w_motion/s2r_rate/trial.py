"""Registered rate stress in independent MuJoCo rooms. Never used on a device."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
from s2r_unified import run,resume,expand
from . import clock,flow
from .clock import HERE,PREVIOUS,PLAN,PIN,require,sha
JOBS=[(site,'pauseC') for site in run.SITES]
@contextmanager
def context(site,tag):
    require((site,tag) in JOBS and sha(PREVIOUS.parent/'SHA256SUMS')==PIN and sha(HERE/'plan.md')==PLAN,'registration')
    original=run.registration
    def register():
        return dict(**original(),rate=dict(parent=PIN,plan=PLAN,pipeline=sha(Path(flow.__file__)),clock=sha(Path(clock.__file__)),
            experiment=sha(Path(__file__)),simulated=True,concurrency=3,overhead_ms=4))
    with patch.object(run,'registration',register),patch.object(run.window,'timeline',clock.schedule),expand.scope(site,tag):
        yield
if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with context(s,k):resume.execute(Path(root),s,k)
