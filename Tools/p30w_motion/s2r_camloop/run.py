"""D timestamps, synthetic images and original closed-loop simulated hardware."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys,json
import numpy as np
from PIL import Image
from s2r_async import route
from s2r_scenecam import run as camera
from s2r_crossdepth import scene as depth
from s2r_crossdepth.clockfit import interp
from s2r_waitstation import scene
from s2r_newaisle import trial
from .timing import timeline,MS,BASE,HERE,clock_gate
from s2r_watch import order

require=scene.require
driver=camera.driver

def pose(history,t,ns):
    return interp(np.array([history[t-40],history[t-20],history[t],history[t]]),ns-(t-40)*MS)

@contextmanager
def clocks(profile):
    schedule=timeline(profile)
    warm=route.Camera.push
    base=scene.loop.trial
    def loop(job):
        # Preserve the true exposure log even when captures slip across a callback.
        class Log(scene.core.Sensors):
            def update(self,t,*args):
                value=super().update(t,*args)
                if t>=0:self.cam=list(self.bus.exposures)
                return value
        with patch.object(scene.core,'Sensors',Log):return base(job)
    def push(self,seq,cam,stamp,ready,flag):
        t=stamp+4*cam-80
        if t<0:return warm(self,seq,cam,stamp,ready,flag)
        if t not in schedule:
            require(t<max_tick,'D stream exhausted')
            return
        i,f,r,due,end,margin=schedule[t]
        require(cam==len(self.pending) and len(self.records)==i-1,'swapped or skipped exposure')
        self.pending.append(flag)
        if cam==0:return
        flags=tuple(self.pending)
        self.pending=[]
        self.c.add((i-1,f,end,margin,flags,True))
        self.records.append((i-1,t,f,end,*flags,1))
        self.exposures.extend((i-1,j,at/MS,end/MS,flags[j],1) for j,at in enumerate((f,r)))
    max_tick=max(schedule)
    def render(args):
        root,_,d,opts=args
        room=camera.scene.Room(d['cfg']['maps'][opts[1]])
        history={}
        records=[]
        class Rig(camera.ex.sim.Sensors):
            def update(self,t,w,*args,**kwargs):
                history[t]=w.data.qpos[:7].copy()
                history.pop(t-60,None)
                return super().update(t,w,*args,**kwargs)
        def renderer(c,arm,cache):
            old=camera.record.original(c,arm,[])
            require(arm=='lookout' and c['shade']==-1,'unsupported mask')
            def packet(origin,start,t,q,last,cam,rng):
                if t not in schedule:return old(origin,start,t,q,last,cam,rng)
                i,f,r,_,_,_=schedule[t]
                ns=(f,r)[cam]
                at=pose(history,t,ns)
                target=driver.cross(c,origin,ns/MS-start if origin is not None else -9999)
                im=Image.fromarray(room.frame(at,cam,target))
                raw=driver.sight.interpret(im)
                vote=driver.classify(im,raw)
                cache.append((t,cam,raw,vote,im))
                records.append((i,t,cam,ns,raw,vote,*at))
                return vote,rng.randint(4,59),im
            return packet
        with patch.object(scene.loop,'trial',loop),patch.object(camera.ex.sim,'Sensors',Rig),patch.object(driver,'packets',renderer):
            entry=camera.source(args)
        require(records and len(records)%2==0,'no camera frames')
        with (root/'camera.npz').open('xb') as f:
            np.savez_compressed(f,exposure=records,pairs=[schedule[r[1]] for r in records[::2]])
        return entry
    with patch.object(order,'OrderedGate',clock_gate(schedule)),patch.object(route.Camera,'push',push),patch.object(camera,'one',render):
        yield

def run(dest,profile,site):
    require(scene.sha(depth.HERE.parent/'SHA256SUMS')==BASE,'input changed')
    original=depth.design
    def design(s):
        d,mode,x,y=original(s)
        require(d['device'] is False and s==site,'simulation only')
        d['d_clock']=dict(profile=profile,start_seq=7,parent=BASE,plan=scene.sha(HERE/'plan.md'),
            run=scene.sha(Path(__file__)),timing=scene.sha(Path(__file__).with_name('timing.py')))
        return d,mode,x,y
    def raw(folder,out,case,d):
        require((folder/'单穿/camera.npz').is_file() and len(list(folder.rglob('trace.npz')))==1,'missing raw')
    # Legacy grader requires exactly 100 ms and rear-first, so score the raw run separately.
    with patch.object(depth,'design',design),depth.scope(),clocks(profile),patch.object(scene,'grade',raw):
        trial.trial(dest/profile,'4',site)
if __name__=='__main__':run(Path(sys.argv[1]).resolve(),*sys.argv[2:])
