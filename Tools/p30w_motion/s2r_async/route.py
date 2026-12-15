"""Simulator only. Source replay and synthetic camera timing never share observations."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import sys
import numpy as np
from s2r_dispatch import mission,spin
from s2r_dispatch.extend import Later
from s2r_dispatch.collate import load,sha,write,require
from .schedule import original,Calendar,PROFILES,MS,simulate_ready,MANIFEST

sim=mission.sim
IDS=['P01','P38','P46','P69']
FAULTS=['gap','first','reorder','deadline','range','clock','gpt']
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_async/main/plan.md'


class Camera:
    def __init__(self,costs,profile,event):
        self.costs=costs
        self.profile=profile
        self.event=event
        self.pending=[]
        self.c=Calendar()
        self.records=[]
        self.exposures=[]
        self.obs=[]
        self.gyro=[]
        self.history=deque(maxlen=26)
        self.previous=-10**15

    def capture(self,t,flags):
        serial=len(self.records)
        require(t==-600+serial*100 and len(flags)==2,'camera grid')
        if serial+1>=len(self.costs):
            self.c.gate.trip('trace_end')
            self.records.append((serial,t,-1,0,*flags,0))
            return
        r=self.costs[serial+1]
        cap,pc=PROFILES[self.profile]
        stamp=(t-4)*MS
        if cap is None:
            ready=stamp+r['age_ns']
        else:
            ready=simulate_ready(stamp+cap*MS,self.previous,r['received_ns'],r['ready_ns'],pc)
        self.previous=ready
        serial_in=serial
        copies=1
        early=[]
        if t==700:
            if self.event=='gap':copies=0
            if self.event=='reorder':serial_in-=1
            if self.event=='first':early=[(stamp+50*MS,True)]
            if self.event=='clock':stamp=ready+1
            if self.event=='deadline':ready=stamp+260*MS
        if copies:self.c.add((serial_in,stamp,ready,r['conversion_ns'],tuple(flags),True),early)
        self.records.append((serial,t,stamp,ready,*flags,copies))
        self.exposures.extend((serial,k,t-k*4,ready/MS,v,copies) for k,v in enumerate(flags))

    def push(self,serial,cam,stamp,ready,flag):
        # The rendering API is called more often. The simulated imager exposes at 10 Hz only.
        t=stamp+4*cam-80
        if t%100:return
        self.pending.append(flag)
        if cam==1:
            self.capture(t,self.pending)
            self.pending=[]

    def tick(self,now):
        t=now-80
        r=self.c.sample(t*MS)
        serial=-1 if r['serial'] is None else r['serial']
        age=-1 if r['age'] is None else r['age']/MS
        self.obs.append((t,serial,age,r['streak'],r['new'],r['early'],r['valid'],bool(r['fault'])))
        return dict(serial=serial,block=not r['valid'],alarm=r['alarm'],unknown=r['unknown'],
                    fault=r['fault'],pair=r['pair'],early=r['early'],age_ms=age)


def run(job):
    root,cam,maps,site,model,profile,event=job
    layout=load(maps)[site]
    clock=Camera(original(cam),profile,event)
    class Rig(sim.Sensors):
        def __init__(self,*args):
            super().__init__(*args)
            self.bus=clock
        def update(self,t,w,mon,goal,trigger):
            gyro=tuple(float(x) for x in w.aged[0])
            clock.history.append(gyro)
            clock.gyro.append((t,t-5,*gyro))
            if -600<=t<-80 and t%100==0:
                pose=(*w.data.qpos[:2],sim.gc.heading(w.data.qpos))
                clock.capture(t,[sim.sight.packet(None,None,t,pose,self.old,k,self.rng)[0] for k in (0,1)])
            value=super().update(t,w,mon,goal,trigger)
            self.cam=list(clock.exposures) if t==-100 else self.cam
            # Replace the 50 Hz rendering log with actual 10 Hz exposures and their modeled delivery.
            if t>=-80:
                del self.cam[-2:]
                if t%100==0:self.cam.extend(clock.exposures[-2:])
            if -600<=t<0:clock.tick(t+80)
            return value
    class Gate(sim.Safety):
        def observe(self,*args):
            super().observe(*args)
            if not spin.good(clock.history):
                self.stop=False
                self.since=self.good_since=None
                self.clearance=False
    with ExitStack() as stack:
        stack.enter_context(patch.object(sim,'Sensors',Rig))
        stack.enter_context(patch.object(sim,'Safety',Gate))
        if event!='normal':
            stack.enter_context(patch.object(sim.sight,'marker',lambda *args:None))
        # Extend observation after REVIEW without changing commanded motion.
        if event not in ('first','normal'):
            # Here settle is used for graph status after a trip only.
            stack.enter_context(patch.object(sim,'Conservative',Later))
        result=mission.simulate((root,site,layout,model,'hybrid',event))
    folder=root/result['folder']
    with (folder/'async.npz').open('xb') as f:
        np.savez_compressed(f,capture=np.asarray(clock.records,dtype='i8'),updates=clock.obs,gyro=clock.gyro)
    return dict(**result,profile=profile,additional=sha(folder/'async.npz'))


def main(camera,maps,out,workers,part):
    mission.offline()
    require(sha(maps)==mission.MAPS,'layout')
    configs=[('goal','normal')] if part=='full' else (
             [(name,'normal') for name in PROFILES if name!='goal'] if part=='speed' else
             [('goal',f) for f in FAULTS] if part=='fault' else [('goal','normal')])
    sites=sorted(load(maps)) if part=='full' else IDS
    out.mkdir()
    for key,_ in configs:(out/key).mkdir(exist_ok=True)
    script=Path(__file__)
    jobs=[(out/p,camera,maps,s,d,p,e) for p,e in configs for s in sites for d in mission.DYNAMICS]
    write(out/'inputs.json',dict(part=part,plan=sha(PLAN),maps=sha(maps),data=MANIFEST,
          files={p.name:sha(p) for p in [script,script.with_name('lease.py'),script.with_name('schedule.py'),mission.HERE]},
          jobs=[job[3:] for job in jobs]))
    with ProcessPoolExecutor(int(workers)) as pool:results=list(pool.map(run,jobs))
    write(out/'results.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]),sys.argv[5])
