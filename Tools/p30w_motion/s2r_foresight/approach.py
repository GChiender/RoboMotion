"""Post hoc two-case probe. No dispatch link or replacement of frozen results."""
from copy import deepcopy
from math import atan2
from pathlib import Path
from unittest.mock import patch
import sys
from . import run
from .predict import suggest
from .rooms import require,sha,HERE

SITES=('J504','J506')
EXTRA=HERE/'补测'
G='单穿'

def extend(m,c):
    p=deepcopy(c)
    leg=p['legs'][2]
    require(leg[-2:]==[[16.2,8.8],[15.6,10.]],'unexpected approach')
    def yaw():
        (x,y),(u,v)=leg[-2:]
        return atan2(v-y,u-x)
    prev=yaw()
    leg[-2]=[16.4,8.4]
    require(abs(yaw()-prev)<1e-12 and suggest(m,p)['action']=='ORIGINAL','view or passage')
    return p

def design():
    spec=run.plan(G,False)
    spec['jobs']=[j for j in spec['jobs'] if j[1] in SITES]
    d=spec['cases'][run.GROUPS[G]]
    cfg=d['cfg']
    for s in SITES:
        cfg['closures'][s]=extend(cfg['maps'][s],cfg['closures'][s])
    d['tasks']=cfg['jobs']=[j for j in cfg['jobs'] if j[0] in SITES]
    spec['diagnostic']=dict(source=sha(Path(__file__)),scope=sha(HERE/'到点补测.md'))
    return spec

def execute(src,out,simulate):
    spec=design()
    with patch.object(run,'plan',return_value=spec):
        if simulate:run.invoke(src/G,2,False)
        run.assess(src/G,out,2,False)
if __name__=='__main__':
    execute(*map(Path,sys.argv[1:3]),sys.argv[3]=='run')
