"""Frozen route harness. Faults injected ONLY inside the synthetic camera."""
from pathlib import Path
from hashlib import sha256
import sys,inspect
from s2r_crossdepth.common_extend import extend
from unittest.mock import patch
import numpy as np
from s2r_pairpath import window
from s2r_pairpath.stages import HERE as PREV
from s2r_camloop import run as base
from s2r_jointloop.fusion import Safety
from s2r_lighting import scene as lighting
from .observer import Monitor

HERE=PREV.parents[1]/'task_p30w_s2r_frameguard/main'
PIN='e2c73b6f7f3f38cc3d2956ddaa5884a0c46ee4beee7cfad05adf41594146b222'
SITES=window.IDS
SIX=window.SIX
ARMS=('clean','front','rear','both','still','shadow')
JOBS=[(s,p) for s in SITES for p in ARMS if p in ARMS[:4] or s in SIX]
require=base.require
def sha(p):return sha256(p.read_bytes()).hexdigest()
def signatures(im):return sha256(im.tobytes()).digest()
def pins():
    return dict(parent=PIN,code=sha(Path(__file__)),logic=sha(Path(__file__).with_name('observer.py')),plan=sha(HERE/'plan.md'))
def injection(tag,cam,t):
    start=500 if tag=='still' else 7900
    return start<=t<start+2000 and tag in ('still','shadow','both',('front','rear')[cam])

def execute(dest,s,tag):
    require((s,tag) in JOBS and sha(PREV.parent/'SHA256SUMS')==PIN,'offline registration')
    clock=window.timeline('rx20')
    times=list(clock)
    frame={}
    class TestRoom(lighting.Room):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.index=[0,0]
            self.last={}
        def frame(self,q,cam,point=None):
            src=super().frame(q,cam,point)
            t=times[self.index[cam]]
            self.index[cam]+=1
            sid=clock[t][0]-1
            if injection(tag,cam,t):src=self.last[cam].copy()
            self.last[cam]=src.copy()
            frame.setdefault(sid,[t,[]])[1].append(signatures(src))
            return src
    module=base.scene.loop
    env=dict(vars(module))
    exec(compile(extend(inspect.getsource(module.trial)),'<post-veto observation>', 'exec'),env)
    def extended(job):
        class Log(base.scene.core.Sensors):
            def update(self,t,*args):
                value=super().update(t,*args)
                if t>=0:self.cam=list(self.bus.exposures)
                return value
        with patch.object(base.scene.core,'Sensors',Log):return env['trial'](job)
    worker=base.scene.worker
    design=base.depth.design
    def prepare(site):
        d,*other=design(site)
        d['frameguard']=dict(**pins(),treatment=tag)
        return d,*other
    def instrument(args,*,mode,case):
        mon=Monitor()
        observe=Safety.observe
        sample=Safety.sample
        track={}
        series=[]
        angle=0
        last=5
        def motion(self,t,xy,gz,at,gyro_at):
            nonlocal angle
            v=observe(self,t,xy,gz,at,gyro_at)
            if t>=0:
                angle+=float(gz)*.02
                track[t]=(*xy,angle)
            return v
        def tick(self,t,visual,clear,beat):
            nonlocal last
            serial=visual['serial']
            if serial>last:
                at,images=frame[serial]
                require(len(images)==2 and clock[at][4]<=t*1000000 and serial==last+1,'timestamp')
                position=track[at]
                value=mon.add(serial,at,*position,tuple(images))
                series.append([t,serial,at,*position,*value])
                last=serial
            if mon.lock and tag!='shadow':self.trip('camera_stuck')
            return sample(self,t,visual,clear,beat)
        with patch.object(Safety,'observe',motion),patch.object(Safety,'sample',tick),patch.object(module,'trial',extended):
            result=worker(args,mode=mode,case=case)
        require(series and frame,'no monitor')
        with (args[0]/'guard.npz').open('xb') as stream:np.savez_compressed(stream,monitor=series)
        return result
    with patch.object(base.scene,'worker',instrument),patch.object(base.depth,'design',prepare),\
         patch.object(base,'timeline',lambda _:clock),patch.object(lighting,'Room',TestRoom):
        base.run(dest,tag,s)
if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
