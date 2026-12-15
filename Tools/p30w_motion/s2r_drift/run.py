"""A separate virtual rig. Inject faults at sensor boundaries, never in the verdict."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from s2r_handoff import routes as parent
from s2r_handoff.routes import g,sha,write,load,require
from . import watch,park

OLD='c0c89e873187edfd558e9eb8c358fedd0d9e0c8d68b3d26c70891f1b597591b1'
FAULTS=('honest','stuck','slow','common','loss','future','repeat','sparse')
MATERIAL={'honest':(.020,1000),'stuck':(.020,1000),'slow':(.040,2000),'common':(.020,1000)}
RULES=('shadow','guard','bounded')
sim=g.sim


def jobs():
    return [(f'P{i}','DW' if i<=84 else 'D',m,case,rule)
            for case in (*FAULTS,'normal')
            for i in (range(81,91) if case=='normal' else (81,82,84))
            for m in ('sr9','fit1')
            for rule in (RULES[1:] if case=='normal' else RULES)]


def run(job):
    out,cam,site,surface,model,case,rule=job
    branch=out/case/rule
    rig=SimpleNamespace(onset=None,time=None,origin=None,freeze=None,zero=True,last=None,
                        previous=None,missing=False,trip=None,flag=None,released=None)
    sensor=watch.Watch()
    depth=[];record=[];timing=[];limits=[];events=[]
    observe=sim.packet
    mu=g.mu
    old_render=sim.render
    actor=watch.Bounded if rule=='bounded' else watch.Brake

    class Witness(actor):
        def apply(self,c,q,v,u):
            rig.zero=bool(abs(c).max()<=1e-10)
            out=super().apply(c,q,v,u)
            limits.append((rig.zero,getattr(self,'unreliable',False),self.progress))
            return out

    def friction(x):
        if rig.friction is not None:return rig.friction
        return mu(x)

    def packet(w):
        x,y,h,z=observe(w)
        if rig.freeze is not None:
            x,y=rig.freeze
        return x,y,h,z

    class Anchor(sim.Check):
        def observe(self,t,xy,msg):
            if msg and rig.freeze is not None and msg[0]>=rig.onset:
                msg=(msg[0],*map(lambda x:round(x,2),rig.freeze))
            return super().observe(t,xy,msg)

    def snapshots(scene,at,qpos):
        # Same synthetic source as the existing independent confirmation channel.
        if case=='common' and rig.onset is not None and at>=rig.onset:qpos=rig.origin
        return old_render(scene,at,qpos)

    class Longer(sim.Conservative):
        def observe(self,t,*args):
            super().observe(t,*args)
            if rig.onset is not None and t<rig.onset+4500:self.stop=False

    class Camera(sim.Sensors):
        def __init__(self,*args):
            super().__init__(*args)
            self.scan_gate=watch.GeometryGate(self.probe_scene)
            self.pose_log={}

        def update(self,t,w,monitor,goal,trigger):
            rig.time=t
            if rig.onset is None and monitor.blocked and t-monitor.block_at==2000 and case!='normal':
                require(rig.zero,'expected zero before injection')
                rig.onset=t
                rig.origin=w.data.qpos[:7].copy()
                if case in ('stuck','slow','common'):rig.freeze=observe(w)[:2]
                rig.floor=float(w.model.geom_friction[0,0])
            if rig.onset is not None:
                if case in MATERIAL:
                    coefficient,length=MATERIAL[case]
                    rig.friction=coefficient if t-rig.onset<length else None
                    w.model.geom_friction[0,0]=rig.friction if rig.friction is not None else rig.floor
                # If a logged false restart would lead to a drive, terminate that branch
                # at the next tick. Do not let this instrumentation count as a prevention.
                if not monitor.blocked and rig.released is None:
                    rig.released=t-20
                    if case in MATERIAL:monitor.trip('end_after_release')
            self.pose_log[t]=(w.data.qpos[:7].copy(),packet(w)[:3])
            self.pose_log.pop(t-120,None)
            pair=None
            if sensor.fault is None and rig.zero and sensor.start is not None and (t-sensor.start)%100==0:
                at=t-100
                pose,prior=self.pose_log[at]
                active=rig.onset is not None and at>=rig.onset
                if active and case=='common':pose=rig.origin
                frame=watch.render(self.probe_scene,at,pose,seed=871)
                if active:
                    if case=='repeat':frame['depth_mm']=depth[-1].copy()
                    elif case=='future':frame['stamp_ms']=t+20
                    elif case=='sparse':frame['depth_mm'][:]=0
                if not (active and case=='loss'):
                    pair=watch.observe(t,self.scan_gate,frame,prior)
                    depth.append(frame['depth_mm'])
                    record.append([t,pair[0],*prior])
            verdict=sensor.update(t,rig.zero,pair)
            if verdict and rig.trip is None:
                rig.trip=t
                rig.flag=verdict
            if verdict and rule!='shadow':monitor.trip('drift_'+verdict)
            value=super().update(t,w,monitor,goal,trigger)
            events.append([t,rig.zero,verdict is not None,monitor.fault is not None,
                     rig.friction or 0.,sensor.distance if sensor.distance is not None else -1])
            return value

    rig.friction=None
    with ExitStack() as scope:
        for mod,field,value in [(parent.brake,'Brake',Witness),(g,'mu',friction),
                 (sim,'Sensors',Camera),(sim,'Check',Anchor),(sim,'packet',packet),
                 (sim,'render',snapshots),(sim,'Conservative',Longer)]:
            scope.enter_context(patch.object(mod,field,value))
        r=parent.run((branch,cam,site,surface,model,'ramp','normal'))
    folder=branch/surface/'ramp'/r['folder']
    with (folder/'monitor.npz').open('xb') as f:
        np.savez_compressed(f,depth=np.stack(depth),stamps=record,ticks=events,anchors=limits)
    result=dict(case=case,variant=rule,site=site,surface=surface,model=model,
          onset=rig.onset,first_alarm=rig.trip,alarm=rig.flag,release=rig.released,
          trace=r['npz'],folder=str(folder.relative_to(out)),source=sha(folder/'result.json'),
          monitor=sha(folder/'monitor.npz'),reason=r['end'],steps=r['acks'])
    write(folder/'monitor.json',result)
    print('guard',site,model,case,rule,rig.onset,rig.trip,rig.flag,rig.released,r['end'],flush=True)
    return result


def main(source,cam,out,nworkers):
    g.d.offline()
    parent.route.original(cam)
    require(sha(source/'SHA256SUMS')==OLD,'source')
    sites=load(source/'全部地图.json')
    grid=jobs()
    require(len(grid)==len(set(grid))==184,'matrix')
    out.mkdir()
    files=[Path(p.__file__) for p in (watch,parent,sim,parent.route,sys.modules['s2r_jointloop.land'],
           sys.modules['s2r_jointloop.land_camera'])]+[Path(__file__),park.TEST/'plan.md',park.TEST/'matrix.md']
    write(out/'冻结.json',dict(grid=grid,mu=MATERIAL,source=OLD,delay_ms=100,seed=871,
            cost_sha=parent.route.MANIFEST,maps=sha(source/'全部地图.json'),
            code={str(p.relative_to(g.ROOT)):sha(p) for p in files}))
    for case in (*FAULTS,'normal'):
        for rule in RULES:
            folder=out/case/rule
            for s in ('D','DW'):(folder/s/'ramp').mkdir(parents=True)
            write(folder/'地图.json',{k:v for k,v in sites.items() if k>='P81'})
    with ProcessPoolExecutor(nworkers) as pool:
        res=list(pool.map(run,[(out,cam,*x) for x in grid]))
    write(out/'结果.json',res)


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
