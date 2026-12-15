"""Run the corrected DW scene through the same sampled-data loop."""
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from . import live,livegrade,depth,depth_scene
from .experiment import HERE,sha

class Terrain:
    def __init__(self,s):
        self.sensor=depth_scene.DepthProjection(s)
        self.m=self.sensor.m
        self.render=self.sensor.render
        self.order=self.sensor.order
    def frame(self,view,q,x,hidden=False):
        p=self.sensor
        d=p.snapshot(view,q,x,self.height,hidden)
        return p.last_rgb if self.raw else d

class Film(live.Film):
    def __init__(self,s,c,view,mode):
        self.s,self.c,self.view=s,c,view
        self.r=Terrain(s)
        self.r.height=.55 if mode=='low' else 1.7
        self.r.raw=mode=='raw'
        p=self.r.sensor
        p.calibrate(view,self.r.height)
        ref=self.r.frame(view,None,None,True)
        self.eye=live.camera.Observer(ref) if self.r.raw else depth.HeightObserver(ref,view,p.grade)
        self.out=[];self.photos=[];self.queue=0
        self.stamp=-120

def specs():
    return [[s,k,v,z] for s,k in [('U801','right'),('U826','left'),('U801','clear')]
        for v in (0,50) for z in (('high','low') if k!='clear' else ('empty','raw'))]

original=live.pins
def pins():
    return {**original(),**{f.name:sha(f) for f in [HERE/'坡面计划.md',Path(__file__),Path(depth.__file__),Path(depth_scene.__file__)]}}

@contextmanager
def installed():
    with patch.multiple(live,Film=Film,specs=specs,pins=pins):
        yield

if __name__=='__main__':
    with installed():
        if sys.argv[1]=='run':live.launch(Path(sys.argv[2]),int(sys.argv[3]))
        elif sys.argv[1]=='check':livegrade.score(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
        else:raise ValueError('mode')
