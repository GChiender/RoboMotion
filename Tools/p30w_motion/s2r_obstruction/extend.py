"""Finish a matched 30 x 6 policy matrix after the Z402 diagnostic, including null interventions."""
from .settle import batch,todo
from .source import HERE,load,put,sha,require,MODES
from pathlib import Path
import sys
def extra(maps):
    initial=set(todo(maps))
    jobs=[('policy',s,m) for m in MODES for s in maps if ('policy',s,m) not in initial]
    require(len(jobs)==146 and not (initial & set(jobs)),'duplicate')
    return jobs
if __name__=='__main__':
    batch(Path(sys.argv[1]),extra(load()),True,int(sys.argv[2]))
