"""Separate closed-loop camera sensitivity. Never modify the nominal set."""
from pathlib import Path
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from functools import partial
import sys
from s2r_lighting import scene as renderer
from s2r_scenecam.run import driver
from . import edge,edge_guard,scene
from .scene import run,require,sha,HERE,G

LIGHT=[('light',s) for s in ('K603','K610','K615')]+[('ramp','K610'),('guard','K610')]

def overlay(image,cam,t,mode):
    if type(t)!=int or t<0 or t%100 or cam not in (0,1) or mode not in ('light','ramp','guard'):
        raise ValueError('grid or mode')
    if mode=='light' or cam or not 129300<=t<=129900:return image
    return edge.cover(image,'ramp',12)[0]

def plan(mode,s):
    require((mode,s) in LIGHT,'control group')
    d,branch=scene.plan('ok',s)
    d['lamp']=dict(mode=mode,power=1.5,inspection_only=True,
        code={f.name:sha(f) for f in (Path(__file__),Path(edge.__file__),Path(edge_guard.__file__),HERE/'光照计划.md')})
    return d,branch

@contextmanager
def optics(mode):
    class Room(renderer.Room):
        def __init__(self,data):
            super().__init__(data,power=1.50)
            self.i=0
        def frame(self,q,cam,point=None):
            require(cam==self.i%2,'paired calls')
            t=self.i//2*100
            self.i+=1
            return overlay(super().frame(q,cam,point),cam,t,mode)
    with ExitStack() as stack:
        stack.enter_context(patch.object(renderer,'Room',Room))
        if mode=='guard':stack.enter_context(patch.object(driver,'classify',edge_guard.guard))
        yield

def single(root,mode,s):
    d,branch=plan(mode,s)
    folder=root/mode/s
    folder.mkdir(parents=True)
    with optics(mode):
        run.invoke(folder/G,1,d,partial(scene.worker,mode=branch,case='ok'))
        scene.grade(folder,folder/'核验','ok',d)
if __name__=='__main__':single(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
