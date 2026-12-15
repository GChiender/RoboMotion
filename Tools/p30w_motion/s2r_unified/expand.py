"""Run the same pending-release evaluation on all remaining registered controls."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
from . import resume,run

JOBS=[(s,'pauseC') for s in run.SITES if s not in resume.EIGHT]
ALL=resume.JOBS+JOBS
@contextmanager
def scope(site,tag):
    if (site,tag) in resume.JOBS:
        yield
        return
    run.require((site,tag) in JOBS,'unregistered handoff evaluation')
    header=run.registration
    def pins():
        return dict(**header(),expansion=run.sha(run.HOME/'expand.md'),expanded=run.sha(Path(__file__)))
    with patch.object(resume,'JOBS',JOBS),patch.object(run,'registration',pins):
        yield

if __name__=='__main__':
    folder,site,tag=sys.argv[1:]
    with scope(site,tag):resume.execute(Path(folder).resolve(),site,tag)
