"""Offline renderer sensitivity. Modify only the illumination, leave perception and route frozen."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_scenecam import run as upstream
from s2r_scenecam.run import sha,require,GROUPS,ex,final
from . import scene
from .context import HERE,load,write
PRIOR=upstream.HERE

def inputs():
    return {p.name:sha(p) for p in (Path(__file__),Path(scene.__file__),Path(scene.__file__).with_name('rays.cc'),
                                   HERE/'plan.md', PRIOR.parent/'SHA256SUMS')}

def plan(group):
    spec=upstream.plan(group)
    require(spec==load(PRIOR/group/'设计.json') and spec['device'] is False,'upstream design')
    return dict(spec,lighting=inputs())

def one(args):
    with patch.object(upstream,'scene',scene):
        return upstream.one(args)

def invoke(root,n,spec):
    require(spec['lighting']==inputs() and spec['group'] in GROUPS,'unfrozen')
    scene.compile_rays()
    with patch.object(ex,'one',one):final.invoke(root,n,spec)
    require(spec['lighting']==inputs(),'illumination changed')

if __name__=='__main__':
    dest=Path(sys.argv[1])
    spec=plan(dest.name)
    if len(sys.argv)>3:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sys.argv[3:]]
        require(len(spec['jobs'])==len(sys.argv)-3,'sites')
    invoke(dest,int(sys.argv[2]),spec)
