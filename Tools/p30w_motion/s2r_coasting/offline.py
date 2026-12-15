"""Full recomputation, independent of incremental audit order and CSV merge."""
from pathlib import Path
import sys
from . import held,check,batch
def verify(root,out,n):
    cfg,tasks,pins=held.freeze()
    check.collect(root,out,n,cfg,tasks,dict(sources=batch.sources(),extra=pins),'holdout','blend')
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
