"""Repeat the frozen models with contact probes. Run the review only after the freeze."""
from pathlib import Path
import json,sys
from .rr_fit import token,controls
from .rr_roll import rollout,q,GRID,NEED

def check(out):
    freeze=json.loads((out/'冻结.json').read_text())
    NEED(freeze['token']==token(out) and tuple(freeze['params'])==GRID[freeze['best'][0]]
         and (freeze['modes'],freeze['ablation'])==controls(freeze['best']),'selection drift')
    return freeze

def replay(o,main,old,out):
    selection=check(out)
    for group,cases in [('dev',q.TRAIN),('review',q.REVIEW)]:
        rollout(o,main,old,out/group,cases,selection['modes'],True)

if __name__=='__main__':replay(*map(Path,sys.argv[1:]))
