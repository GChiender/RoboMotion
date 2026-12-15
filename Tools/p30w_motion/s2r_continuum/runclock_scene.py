"""Run MuJoCo, swapping only the post-dispatch camera clock and warming the new room."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import os,sys,json,heapq
import numpy as np
from PIL import Image
from s2r_async.schedule import Calendar
from s2r_headstart import trial
from s2r_unified import run
from s2r_rate import capture
from s2r_lighting.scene import Room
from .runclock import MS,STEP,WARM_MS,local,require_still

ROOT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_continuum/runclock'
TAG='pauseC'
require=trial.require
sha=trial.sha
base=run.base
def registration(cut,src):
    return dict(cut_ms=cut,init_ms=WARM_MS,patch=sha(Path(__file__)),contract=sha(ROOT/'plan.md'),
                clock=sha(Path(__file__).with_name('runclock.py')),offline=True,
                transport=sha(src) if src else sha(trial.clock.path("ahead")))

def measured():
    require(sha(trial.HERE.parent/'SHA256SUMS')=='b35868cd1d48e4681804060beeefa7c1e82929c53074fd6b0b9a06f0c5781bdd','parent')
    return list(trial.schedule('ahead').values())

class Init:
    """Feed the existing ordered Calendar with actual dual exposures from the new warm pose.
    At the seam rebase only local serial numbers, keeping all timing and pending pairs."""
    def __init__(self,warm,root):
        self.warm=warm
        self.root=root
        self.bus=Calendar()
        self.history={}
        self.frames=[]
        self.capture=[]
        self.log=[]
        self.ready=False

    def update(self,t,w,rig):
        if t>=0:return
        self.history[t]=w.data.qpos[:7].copy()
        if t in self.warm:
            if not self.frames:self.room=Room(rig.probe_scene)
            i,f,r,q,end,margin=self.warm[t]
            flags=[]
            for cam,stamp in enumerate((f,r)):
                pose=base.pose(self.history,t,stamp)
                rgb=self.room.frame(pose,cam,None)
                im=Image.fromarray(rgb)
                raw=base.driver.sight.interpret(im)
                flags.append(base.driver.classify(im,raw))
                self.frames.append(rgb)
            local_id=len(self.capture)
            self.capture.append([local_id,t,f,r,q,end,margin,*flags])
            self.bus.add((local_id,f,end,margin,tuple(flags),True))
        v=self.bus.sample(t*MS)
        require(not v['fault'],'cold start fault')
        self.log.append([t,-1 if v['serial'] is None else v['serial'],-1 if v['age'] is None else v['age'],int(v['new']),v['streak']])

    def install(self,bus):
        require(not self.ready and len(self.capture)==len(self.warm) and len(self.log)==159,'initialization')
        self.ready=True
        shift=len(self.capture)-6
        def relabel(row):
            require(row[0]>=shift,'warm backlog')
            return (row[0]-shift,*row[1:])
        gate=self.bus.gate
        require(gate.current is not None and gate.last==-STEP and not gate.pending and not gate.fault and gate.count>=3,'no valid warm stream')
        gate.current=relabel(gate.current)
        require_still(gate.current[1]-gate.current[3],-STEP)
        self.bus.queue=[(t,relabel(row)) for t,row in self.bus.queue]
        heapq.heapify(self.bus.queue)
        bus.c=self.bus
        bus.records=[]
        bus.exposures=[]
        for n,(_,at,f,r,q,end,margin,a,b) in enumerate(self.capture[-6:]):
            bus.records.append((n,at,f,end,a,b,1))
            bus.exposures.extend([(n,0,f/MS,end/MS,a,1),(n,1,r/MS,end/MS,b,1)])
        require(len(bus.obs)==0,'legacy prefeed')
        # The inherited audit splits observations at tick 30. Keep real warm history there.
        for t,i,age,new,streak in self.log[-30:]:
            bus.obs.append((t,i-shift,age/MS,streak,new,False,streak>=3,False))
        with (self.root/'warm.npz').open('xb') as f:
            np.savez_compressed(f,rgb=self.frames,capture=self.capture,log=self.log)

@contextmanager
def on_clock(s,cut,warm,schedule,root,independent,src=None):
    parent=base.clocks
    clock_gate=base.clock_gate
    def gate(rows):
        local_tail=dict(list(warm.items())[-6:])
        return clock_gate({**local_tail,**rows})
    @contextmanager
    def clocks(profile):
        cold=Init(warm,root)
        with parent(profile):
            camera=base.route.Camera
            push=camera.push
            on_tick=camera.tick
            sensors=base.camera.ex.sim.Sensors
            class Rig(sensors):
                def update(self,t,w,*args,**kwargs):
                    cold.update(t,w,self)
                    return super().update(t,w,*args,**kwargs)
            final=max(schedule)
            def limited(bus,serial,cam,stamp,ready,flag):
                t=stamp+4*cam-80
                if t<0:return
                if t>final:return
                return push(bus,serial,cam,stamp,ready,flag)
            def tick(bus,now):
                if now<80:return
                if now==80:cold.install(bus)
                return on_tick(bus,now)
            with patch.object(camera,'push',limited),patch.object(camera,'tick',tick),patch.object(
                    camera,'capture',lambda bus,t,*_:bus.records.append((0,t,0,0,0,0,0))),patch.object(base.camera.ex.sim,'Sensors',Rig):
                yield
        require((root/'warm.npz').is_file(),'warm clock was not used')
    with trial.register(s,TAG,'ahead',independent=independent):
        previous=run.registration
        def pin():return dict(**previous(),shared_clock=registration(cut,src))
        with patch.object(run,'registration',pin),patch.object(run.window,'timeline',lambda _:schedule),patch.object(
                base,'clocks',clocks),patch.object(base,'clock_gate',gate):
            yield


@contextmanager
def stage(s,cut,root,independent,src=None):
    from .runclock_external import parse,whole
    rows=parse(src)
    if cut is None:
        require(s=='V702','opening site')
        with trial.register(s,TAG,'ahead',independent=independent):
            if not src:
                yield
            else:
                original=run.registration
                def pin():return dict(**original(),shared_clock=registration(cut,src))
                with patch.object(run,'registration',pin),patch.object(run.window,'timeline',lambda _:whole(rows)):
                    yield
        return
    warm,data=local(rows,cut)
    with on_clock(s,cut,warm,data,root,independent,src):
        yield

if __name__=='__main__':
    root=Path(sys.argv[1])
    s=sys.argv[2]
    cut=None if sys.argv[3]=='first' else int(sys.argv[3])
    src=Path(sys.argv[4]) if len(sys.argv)==5 else None
    require(not os.environ['CUDA_VISIBLE_DEVICES'] and s in ('V702','V703','V706'),'room')
    with stage(s,cut,root,False,src):
        capture.execute(root/'试验',s,TAG)
