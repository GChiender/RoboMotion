"""Longer suffix evidence. Reuse exactly the same simulation and release logic."""
from pathlib import Path
from contextlib import contextmanager
import sys,inspect
from unittest.mock import patch
from hashlib import sha256
from .guard import Evidence
from .real_long import extended
from . import run

class Candidate(Evidence):
    def __init__(self):
        super().__init__()
        self.buffer=[]

    def put(self,n,t,x,y,a,h,armed):
        previous=self.last
        super().put(n,t,x,y,a,h,armed)
        if self.last==previous:return
        if previous and n!=previous[0]+1:self.buffer=[]
        self.buffer=(self.buffer+[tuple(h)])[-11:]
        self.periods=tuple(extended(column) for column in zip(*self.buffer))
        if armed and not self.alarm:self.alarm=sum(1<<j for j,p in enumerate(self.periods) if p)

JOBS=[(s,k) for k in ('four','seven') for s in run.SITES]

@contextmanager
def scope():
    before=run.registration
    old=run.design
    def pins():
        return dict(**before(),trial=run.sha(Path(__file__)),plan2=run.sha(run.HOME/'long.md'),
            extra=sha256(inspect.getsource(extended).encode()).hexdigest())
    def design(s,tag):
        r,a,b,mask,l=old(s,'odd')
        return r,a,b,mask,l[:4] if tag=='four' else l
    with patch.multiple(run,Evidence=Candidate,registration=pins,design=design,JOBS=JOBS):
        yield

if __name__=='__main__':
    with scope():run.execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
