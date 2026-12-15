"""Commit the matrices and simulation code before any formal job starts."""
from .source import *
from s2r_obstruction import lock as previous
from . import dispatch
import sys
def manifest():
    old=previous.freeze()
    require(old==json.loads((PRIOR/'冻结.json').read_text()),'controller')
    files=[Path(__file__).with_name(n+'.py') for n in ('dispatch','source','panel','anchor','world','epoch','epoch_current','freeze')]
    files.extend([HERE/'plan.md',MAPS/'场景.csv',PRIOR/'评估/工单.csv',PRIOR.parent/'optic/正式/增益对照.csv'])
    return dict(files={str(f):sha(f) for f in files},parent=PIN,previous=sha(PRIOR/'冻结.json'),offline=True,
        excluded=len(excluded()),jobs=[[r['site'],m] for r in panel() for m in CASES])
def check():
    require(json.loads((HERE/'冻结.json').read_text())==manifest(),'changed')
if __name__=='__main__':
    dest=HERE/'冻结.json'
    if dest.exists():check()
    else:put(dest,manifest())
    print(sha(dest))
