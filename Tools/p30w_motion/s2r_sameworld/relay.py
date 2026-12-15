"""Station handoff within one MuJoCo integrator. The adapter is local to one offline process."""
from pathlib import Path
import json,os
from hashlib import sha256
import numpy as np
from PIL import Image
from s2r_station import contact
from s2r_wheelhold import witness,witness_plant
from s2r_earlystop import fixtures
from s2r_watch.stage import Gate
from s2r_continuum.core import require,sha
from .ticket import accepted

def write(p,data):
    with p.open('x') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)

def physical(w):
    d=w.data
    return np.r_[d.qpos[:7],d.qvel[:6],d.qpos[w.qi],d.qvel[w.vi]]

class Round:
    def __init__(self,folder,arm,world,probe,camera,monitor):
        self.folder=folder
        self.arm=arm
        self.cut=None
        self.window=[]
        self.held=(world,world.model,world.data,world.actor,probe,camera,camera.bus,monitor)
        self.ids=set()
        self.sources=[]
        self.boundary=[]
        self.records=[]
        self.counts=[]
        self.last=None
        self.zero=float(world.data.time)
        self.mode=None
        self.release=None
    def tick(self,t,w,probe,cam,m):
        current=(w,w.model,w.data,w.actor,probe,cam,cam.bus,m)
        require(all(u is v for u,v in zip(current,self.held)) and
            (t==0 if self.last is None else t-self.last==20) and
            abs(w.data.time-self.zero-(t+3200)/1000)<1e-6,'physics discontinuity')
        self.last=t
        if self.cut is not None and t<=self.cut+4000:self.stamp(t,w,cam)
    def stamp(self,t,w,cam):
        self.boundary.append([t,float(w.data.time),*physical(w)])
    def authorize(self,t,cam,m,ok):
        if self.cut is None or self.release is not None or m.fault:return ok
        xy=cam.observed
        v=cam.visual
        seen=dict(xy=list(xy[:2]),yaw=xy[2],still=bool(m.stop),healthy=bool(not m.fault and m.connected),
            range_ms=cam.extra.stamp,serial=v['serial'],age_ms=v['age_ms'],free=bool(cam.clear and not v['block']),
            blocked=bool(m.blocked),ok=bool(ok))
        ready=self.bay.sample(t,**seen)
        self.window.append(dict(t=t,**seen,ready=ready,phase=self.bay.phase))
        if self.bay.phase=='review':m.trip('second_observation')
        if ready:
            require(t-self.cut>=3000 and v['serial']>self.serial and t-v['age_ms']>=self.cut,'old opening')
            self.release=t
        return ready
    def picture(self,station,im,t,action,a,gc):
        first=self.cut is None
        name=self.folder if first else self.folder/'second'
        if not first:
            im=next(self.source)
            if self.arm=='copy' and station==2:
                with Image.open(self.folder/'station2.png') as f:im=f.copy()
        fp=sha256(im.tobytes()).hexdigest()
        if first:prediction=gc.classify(im)
        else:
            ctx=a.run
            prediction=self.reader.vote(im)
            if fp in self.ids:
                prediction='unknown'
                ctx.monitor.trip('cross_mission_duplicate')
            else:
                ctx.panel.observe(t,a._index,a._active,prediction)
                if ctx.panel.reason:ctx.monitor.trip(ctx.panel.reason)
        self.ids.add(fp)
        p=name/f'station{station}.png'
        with p.open('xb') as fd:im.save(fd,format='PNG')
        self.sources.append(dict(job=1 if first else 2,number=station,t=t,action=action,
                    image=sha(p),pixels=fp,vote=prediction,path=p.relative_to(self.folder).as_posix()))
        return prediction
    def finish(self,t,graph,events,checks,replies,tasks,w,m,cam,cmd):
        lo=0 if self.cut is None else self.cut
        valid=accepted(events[-1],[x for x in checks if x['ms']>lo],[x for x in replies if x['ms']>lo],
                 len(tasks),bool(m.stop and cam.settle.stop and not np.any(cmd) and not m.fault and not m.blocked))
        require(valid,'incomplete graph returned success')
        if self.cut is None:
            self.cut=t
            self.serial=cam.visual['serial']
            self.stamp(t,w,cam)
            self.first=dict(home=t,session=graph.g.key,mode=graph.mode,attempts=graph.run.attempts,
                route=graph.digest,serial=self.serial,first_start=cam.start,first_origin=cam.origin)
            write(self.folder/'home.json',self.first)
            print('home',t,graph.g.key,flush=True)
            return False
        return True
    def again(self,old,scene,cam):
        ctx=old.run
        ctor=type(old).__bases__[0]
        site=old.site
        old.close()
        second=self.folder/'second'
        second.mkdir()
        # Keep the camera/range streams, the monitor, and all state of the original plant.
        self.bay=Gate(scene['start'])
        self.bay.last=self.cut
        self.bay.image=self.serial
        self.bay.new_image=self.cut
        source=contact.signal('trip' if self.arm=='contact' else 'ok')
        bound,observer,self.records,self.counts=witness.connect(site,source,witness_plant.device())
        ctx.panel=bound.start(second/'panel.jsonl')
        self.reader=observer(True)
        self.program=[dict(n=i,expected='normal',variant='clean',seed=9720000+int(site[1:])*100+i) for i in (1,2,3)]
        self.source=fixtures.frames(self.program)
        self.mode='hybrid' if old.mode=='gpt' else 'gpt'
        g=ctor(site,scene,self.mode,'revisit-normal-sr9',ctx)
        require(g.digest==old.digest and g.g.key!=old.g.key and g.steps==old.steps,'wrong route')
        ctx.graph=g
        return g
    def save(self,a,t,end,m):
        write(self.folder/'rounds.json',dict(cut=self.cut,release=self.release,session=a.g.key,mode=a.mode,
           counter=t,reason=end,fault=m.fault,attempts=a.run.attempts,receipts=self.records,shafts=self.counts,
           window=self.window,pictures=self.sources,arm=self.arm,offline=True,hardware=False))
        with (self.folder/'boundary.npz').open('xb') as f:np.savez_compressed(f,records=self.boundary)
