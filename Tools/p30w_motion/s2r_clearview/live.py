"""Causal image capture in the simulated world. No physical interface."""
import sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from . import camera_scene as scene,camera,feed,matrix,experiment as exp
from .experiment import study,old,require,HERE,sha,write

class Film:
    def __init__(self,s,c,view,mode):
        self.s,self.c,self.view=s,c,view
        self.r=scene.Projection(s)
        if mode=='cyan':self.r.m.geom('target').rgba[:]=[.035,.76,.87,1]
        ref=self.r.frame(view,None,None,True)
        self.eye=(camera.Observer if mode=='raw' else camera.MaskObserver)(ref)
        self.out=[];self.photos=[];self.queue=0
        self.stamp=-120
    def capture(self,t,q):
        if t<-120:return
        stamp=self.stamp
        if t==feed.pose_clock(stamp):
            c=self.c
            x=scene.position('medium' if c['target'] else 'empty',c['side'],stamp-c['reference']+1648)
            rgb=self.r.frame(self.view,q,x)
            vote=self.eye.sample(stamp,rgb)
            self.photos.append((q.copy(),hashlib.sha256(rgb.tobytes()).hexdigest()))
            self.out.append((self.s,stamp,stamp+80,bool(vote['warning']),vote['quality']))
            self.stamp+=50
        else:require(t<feed.pose_clock(stamp),'missed exposure')
    def read(self,t):
        a=self.queue
        while self.queue<len(self.out) and self.out[self.queue][2]<=t:self.queue+=1
        return self.out[a:self.queue]

def specs():
    return [[s,k,v,z] for s,k,z in [('U801','right','mask'),('U826','left','mask'),
        ('U801','clear','mask'),('U801','clear','raw'),('U826','left','cyan')] for v in (0,50)]
def pins():
    return {f.name:sha(f) for f in [HERE/'在线计划.md',Path(__file__),Path(scene.__file__),Path(camera.__file__),Path(feed.__file__)]}
def test(args):
    root,model,d,spec=args
    s,k,v,z=spec;k='avoid_'+k
    a=root/'_'.join(map(str,spec))
    a.mkdir();base=a/'三维'
    j=['standard','medium',s,k,'lookout']
    dst=old.folder(base,j)/k/j[-1]/'mask/alert'
    study.runs.e.previous.sim.tx.prepare(dst,d['cfg']['maps'])
    bus=Film(s,d['cfg']['conditions'][k][s],v,z)
    class Capture(old.mission.Sensors):
        def update(self,t,w,*args,**kw):
            bus.capture(t,w.data.qpos)
            return super().update(t,w,*args,**kw)
    try:
        with patch.object(old.mission,'Sensors',Capture),patch.object(old,'deliver',lambda stream:bus.read):
            rec=exp.run((base,model,d,j))
    finally:bus.r.render.close()
    assert len(bus.photos)==len(bus.out)>0
    q,dig=zip(*bus.photos)
    np.savez_compressed(a/'图像.npz',q=q,frame=dig)
    write(a/'消息.json',bus.out)
    return dict(spec=spec,rec=rec,film=sha(a/'图像.npz'),packets=sha(a/'消息.json'))
def launch(root,n):
    d=matrix.cases()[0]['standard'];model=study.model()
    root.mkdir()
    plan=dict(inputs=pins(),device=False,settings=matrix.stamps(),jobs=specs(),base=exp.pins())
    write(root/'设计.json',plan)
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(test,[(root,model,d,j) for j in specs()]))
    require(pins()==plan['inputs'],'sources')
    write(root/'回执.json',results)

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
