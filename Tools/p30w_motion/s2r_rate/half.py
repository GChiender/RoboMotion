"""Alternative 15 Hz idealized double-worker comparison, same fail-closed logic."""
import sys
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from functools import lru_cache
from s2r_unified import run
from . import capture
from .clock import model,delivered,require,MS,HERE,sha
@lru_cache(None)
def timeline(tag):
    require(tag=='rx20','profile')
    data={}
    for a in model(2,10,2,4):
        t=delivered(a['rear'])//MS
        require(t not in data and t*MS-40*MS<=a['front']<a['rear']<=t*MS<a['dq']<=a['commit'],'cadence')
        data[t]=tuple(a[key] for key in ('seq','front','rear','dq','commit','margin'))
    return data
@contextmanager
def register(s,k):
    with capture.register(s,k):
        origin=run.registration
        def pin():
            rec=origin()
            rec['rate'].update(concurrency=2,treatment='half',link_ms=10,rate_plan=sha(HERE/'half.md'),source=sha(Path(__file__)))
            return rec
        with patch.object(run,'registration',pin),patch.object(run.window,'timeline',timeline):
            yield
if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with register(s,k):capture.execute(Path(root),s,k)
