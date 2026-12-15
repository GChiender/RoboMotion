"""Original and extended station approaches. Identical frozen motion and perception."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_unseen import run as origin,rating
from .rooms import HERE,BANK,load,sha,require,versions

FROZEN='4216ad25200f3bd2d71b307f59202db849f6e72e01d3007e12293b1169303600'
G='单穿'
ROUTES=('原路','延长')
def bank():
    require(sha(BANK)==FROZEN,'map bank')
    b=load(BANK)
    require(b['device'] is False and b['versions']==versions(),'versions')
    return b
def plan(label,g=G):
    b=bank()
    require(label in ROUTES and g in ('单穿','空场'),'route')
    if label==ROUTES[1]:b['closures']=b['extended']
    with patch.multiple(origin,BANK=BANK,FROZEN=FROZEN,rooms=lambda:b):
        spec=origin.plan(g)
    require(len(spec['jobs'])==32,'complete plan')
    spec['approach']=dict(name=label,code=sha(Path(__file__)),same_heading=True)
    return spec

def invoke(root,n,spec,worker=origin.checked):
    with patch.object(origin,'BANK',BANK),origin.scene(root.name),patch.object(origin.base.upstream,'source',worker):
        origin.lit.invoke(root,n,spec)
    require(sha(BANK)==FROZEN and spec['approach']['code']==sha(Path(__file__)),'changed')

def assess(root,out,n,spec):
    with patch.object(origin,'plan',lambda g:spec if g==root.name else None):
        rating.evaluate(root,out,n)

if __name__=='__main__':
    root=Path(sys.argv[2])
    spec=plan(root.parent.name)
    require(root.name==G,'roster')
    n=int(sys.argv[3])
    if sys.argv[1]=='run':invoke(root,n,spec)
    elif sys.argv[1]=='check':assess(root,Path(sys.argv[4]),n,spec)
    else:raise ValueError('request')
