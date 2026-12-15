"""Offline LangGraph/MuJoCo runs on registered scenes. No external clients."""
import inspect,sys,io,json
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import numpy as np
from PIL import Image
from s2r_frameguard.run import (base,lighting,window,Safety,require,sha,signatures,
    extend,HERE as PRIOR,SITES)
from s2r_watch.stage import Gate
from .guard import Evidence,period

HOME=PRIOR.parents[1]/'task_p30w_s2r_unified/main'
PARENT='081fe1308108088fe8dbb4df796c3154b4f47aec971b56eb0f0668076567a8f3'
TAGS=('native','startF','startR','releaseR','front','rear','both','cycle','missing','odd','clear','clean')
JOBS=[(s,k) for k in TAGS for s in SITES]
def registration():
    return dict(parent=PARENT,plan=sha(HOME/'plan.md'),run=sha(Path(__file__)),
        logic=sha(Path(__file__).with_name('guard.py')),period=sha256(inspect.getsource(period).encode()).hexdigest())

def design(site,tag):
    p=PRIOR/'试验/clean/4/ok'/site
    start=json.loads(next(p.rglob('review.json')).read_text())['restarts'][0][1]
    if tag in ('clean','native','missing'):return start,0,0,0,()
    if tag=='releaseR':return start,start-360,start+1640,2,()
    if tag in ('startF','startR','clear'):
        return start,500,2500 if tag=='clear' else 4500,dict(startF=1,startR=2,clear=3)[tag],()
    cycle=(70,85,95)
    if tag=='odd':cycle+=(80,92,75,88)
    return start,7900,9900,dict(front=1,both=3).get(tag,2),cycle if tag in ('odd','cycle') else ()

def execute(dest,site,tag):
    require((site,tag) in JOBS and sha(PRIOR.parent/'SHA256SUMS')==PARENT,'offline registration')
    restart,a,b,mask,qualities=design(site,tag)
    clock=base.timeline('native') if tag=='native' else window.timeline('rx20')
    times=list(clock)
    frames={}
    class Inject(lighting.Room):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.count=[0,0]
            self.last={}
            self.cursor=0
        def frame(self,q,cam,point=None):
            src=super().frame(q,cam,point)
            t=times[self.count[cam]]
            self.count[cam]+=1
            if mask&(1<<cam) and a<=t<b:
                src=self.last[cam].copy()
                if qualities:
                    with io.BytesIO() as buf:
                        Image.fromarray(src).save(buf,'JPEG',quality=qualities[self.cursor%len(qualities)])
                        self.cursor+=1
                        buf.seek(0)
                        with Image.open(buf) as im:src=np.array(im)
            else:self.last[cam]=src.copy()
            frames.setdefault(clock[t][0]-1,[t,[]])[1].append(signatures(src))
            return src
    module=base.scene.loop
    env=dict(vars(module))
    exec(compile(extend(inspect.getsource(module.trial)),'<extended review>', 'exec'),env)
    def extended(job):
        class Log(base.scene.core.Sensors):
            def update(self,t,*args):
                value=super().update(t,*args)
                if t>=0:self.cam=list(self.bus.exposures)
                return value
        with patch.object(base.scene.core,'Sensors',Log):return env['trial'](job)
    worker=base.scene.worker
    original=base.depth.design
    def prepare(s):
        d,*other=original(s)
        d['unified']=dict(**registration(),treatment=tag)
        return d,*other
    def instrument(args,*,mode,case):
        evidence=Evidence()
        observe=Safety.observe
        sample=Safety.sample
        handoff=Gate.sample
        track={}
        received=[]
        checks=[]
        angle=0
        last=5
        armed=False
        def motion(self,t,xy,gz,at,gyro_at):
            nonlocal angle
            if t>=0:
                angle+=float(gz)*.02
                track[t]=(*xy,angle)
            if tag=='missing' and t==8000:
                self.watch(t)
                return
            return observe(self,t,xy,gz,at,gyro_at)
        def review(t,stage,serial):
            denied=serial!=last or evidence.reject()
            checks.append((t,stage,serial,int(denied)))
            return denied
        def start(self,t,**kwargs):
            nonlocal armed
            prior=self.release
            ok=handoff(self,t,**kwargs)
            if ok and prior is None and self.release==t:
                if review(t,1,kwargs['serial']):
                    self.release=None
                    self.phase='review'
                    return False
                armed=True
            return ok
        def tick(self,t,visual,clear,beat):
            nonlocal last
            serial=visual['serial']
            if serial>last:
                at,images=frames[serial]
                require(len(images)==2 and clock[at][4]<=t*1000000 and serial==last+1,'timestamp')
                position=track[at]
                evidence.put(serial,at,*position,images,armed)
                received.append([t,serial,at,*position,evidence.raw,evidence.moving,
                    *evidence.periods,int(armed),evidence.alarm,int(evidence.reject())])
                last=serial
            if evidence.alarm:self.trip('camera_stuck')
            ok=sample(self,t,visual,clear,beat)
            if ok and self.blocked and t%200==0 and review(t,2,serial):
                self.trip('camera_restart')
                return False
            return ok
        with patch.object(Safety,'observe',motion),patch.object(Safety,'sample',tick),\
             patch.object(Gate,'sample',start),patch.object(module,'trial',extended):
            result=worker(args,mode=mode,case=case)
        require(received and frames,'no monitor')
        with (args[0]/'unified.npz').open('xb') as stream:
            np.savez_compressed(stream,received=received,checks=np.array(checks,dtype=int).reshape(-1,4))
        return result
    with patch.object(base.scene,'worker',instrument),patch.object(base.depth,'design',prepare),\
         patch.object(base,'timeline',lambda _:clock),patch.object(lighting,'Room',Inject):
        base.run(dest,tag,site)
if __name__=='__main__':execute(Path(sys.argv[1]).resolve(),*sys.argv[2:])
