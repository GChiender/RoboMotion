"""Conservative endpoint estimated solely from the last three observations. Synthetic veto source."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from math import hypot,sqrt,dist
from pathlib import Path
import sys
from unittest.mock import patch
from . import hold_run as sim
from .hold_run import Adapter,Plant,Monitor,ROOT,gc,sha,read,write,require
from .hold_beacon import Check,MODES

PLAN=ROOT/'unit_tests/task_p30w_s2r_traction/hold/guard.md'


def margin(prev,v):
    return max(hypot(*v),hypot(1.5*v[0]-.5*prev[0],1.5*v[1]-.5*prev[1]))+2*sqrt(2)*1.e-6/.02


class Conservative(Monitor):
    def __init__(self,continuous):
        super().__init__(continuous)
        self.slopes=deque(maxlen=25)
        self.dv=None

    def observe(self,t,xy,gz,at,gyro_at):
        old=self.prev
        was=self.stop
        since=self.since
        idx=len(self.resets)
        super().observe(t,xy,gz,at,gyro_at)
        if self.fault or old is None:return
        v=((xy[0]-old[0])*50,(xy[1]-old[1])*50)
        if self.dv is not None:self.slopes.append(margin(self.dv,v))
        self.dv=v
        self.peak=max(self.slopes,default=0.)
        self.spin+=.000005
        self.stop=bool(self.stop and len(self.slopes)==25 and self.peak<=.01 and self.spin<=.05)
        if not self.stop:
            self.good_since=None
            self.since=None
            self.clearance=False
            if self.blocked and was:
                self.resets[idx:]=[(t,since,self.peak,self.spin)]


def worker(job):
    root,scene,terrain,model,kd,mode,kind,variant,mark=job
    folder=root/(model+'_k'+str(kd)+'_'+terrain+'_'+mode+'_'+kind+'_'+variant)
    folder.mkdir(exist_ok=True)
    tick=-3200;first=None
    queue={};channel=[];applied=[]
    check=Check()
    sensor=sim.packet
    def deliver(w):
        nonlocal tick
        tick+=20
        if tick%100==0 and not(kind=='anchor_loss' and tick>=5000):
            x,y=map(float,w.data.qpos[:2])
            if kind=='common_bias' and tick>=5000:x+=.065*min(1.,(tick-5000)/3000)
            queue[tick+100]=(tick,round(x,2),round(y,2))
        return sensor(w)

    class Veto(Conservative if variant=='guard' else Monitor):
        def observe(self,t,xy,gz,at,gyro_at):
            super().observe(t,xy,gz,at,gyro_at)
            message=queue.pop(t,None)
            fault=check.observe(t,xy,message)
            if fault:self.trip(fault)
            if message is not None or fault:
                channel.append((t,message,check.last,check.latest,fault))

    class Agent(Adapter):
        def after(self,t,r):
            nonlocal first
            super().after(t,r)
            if r['status']=='STEP_DONE' and first is None:first=t

    class Wind(Plant):
        def step(self,w,cmd):
            if kind in ('clearance','handoff','new_force'):
                now=len(self.elapsed)*20-3200
                force,duration,start=(-27.,120,3300) if kind=='new_force' else (
                     24.,100,3000 if kind=='clearance' else None if first is None else first+20)
                active=start is not None and start<=now<start+duration
                w.data.xfrc_applied[w.model.body('base_link').id,1]=force if active else 0.
                if active:applied.append((now,force))
            return super().step(w,cmd)

    with patch.object(sim,'Monitor',Veto),patch.object(sim,'Adapter',Agent),patch.object(sim,'Plant',Wind),patch.object(sim,'packet',deliver):
        e=sim.simulate(scene,terrain,model,kd,True,mark,mode,folder)
    log=folder/(scene['id']+'.observer.json')
    write(log,dict(anchor=channel,pulses=applied,first_feedback_ms=first))
    return dict(**e,observer=sha(log),kind=kind,variant=variant)


def run(base):
    root=base/'guard'
    root.mkdir()
    marks=read(base/'plan.json')['marks']
    jobs=[]
    def add(scene,terrain,m,kd,kind,variant='guard'):
        mode='drift' if kind in ('odometry_bias','common_bias') else 'clean'
        jobs.append((root,scene,terrain,m,kd,mode,kind,variant,marks[terrain+'_'+scene['id']]))
    layouts=gc.unseen()[2:]
    for model in ('sr9','fit1'):
        for s in layouts:
            for terrain in gc.TERRAINS:
                add(s,terrain,model,12,'primary')
                if s['id'] in ('P39','P41') and terrain in ('up2','down_band'):
                    for kd in (5,6):add(s,terrain,model,kd,'stress')
                if s['id'] in ('P40','P42') and terrain in ('up_band','down_band'):
                    for v in ('no_margin','guard'):add(s,terrain,model,12,'new_force',v)
            if s['id'] in ('P39','P41'):
                for k in ('clearance','handoff'):add(s,'up2',model,12,k)
        for k in MODES:add(layouts[0],'up2',model,12,k)
    require(len(jobs)==80,'matrix')
    write(root/'plan.json',dict(code=sha(Path(__file__)),design=sha(PLAN),initial=sha(base/'plan.json'),
            existing=sha(base/'汇总.json'),beacon=sha(base/'beacon/plan.json'),trials=len(jobs)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        entries=list(pool.map(worker,jobs))
    write(root/'runs.json',entries)


if __name__=='__main__':run(Path(sys.argv[1]))
