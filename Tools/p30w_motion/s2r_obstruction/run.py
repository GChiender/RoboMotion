"""One offline job and, only on validated closure, a second job without teleportation."""
from pathlib import Path
from contextlib import closing
import json,sys,time,traceback,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from math import dist
from .source import load,require,sha,put,MODES,policy,HERE
from .route import Job,near,augment,EPS,RADIUS,replacement
from .world import Rig,gc
from . import optic
from .optic_gate import StationGate
from hashlib import sha256
import numpy as np

def simulate(root,site,mode,entry,arm):
    require(mode in MODES,'mode')
    m,s,cfg=entry
    folder=root/arm/(site+'_'+mode)
    folder.mkdir()
    nominal=cfg['normal']['result']
    extra=cfg.get(mode,{'extra':[]})['extra']
    rig=Rig(site,s,extra,arm)
    changes=augment(s,extra)
    events=[];visits=[];replies=[];plans=[];sign={}
    plan=nominal
    def tick(**kw):return job.tick(rig.ms,rig.monitor.stop,**kw)
    rig.heartbeat=tick
    def cancel():
        require(tick(block=True)=='HOLD','missing pause')
        rig.idle()
        require(tick(block=True,cancel=True)=='CANCELLED','missing cancel')
        rig.idle(1000)
        require(rig.monitor.stop,'brake')
    def mission():
        nonlocal job,plan,sign
        for phase in range(2):
            plans.append(plan)
            interrupted=False
            with closing(Job(f'path-{site}-{mode}-{phase}',plan,events)) as job:
                if not phase and mode=='reject':
                    rig.solids(True)
                    require(near(changes,plan['legs'][0])<RADIUS-EPS,'dispatch check')
                    cancel()
                    return 'refused'
                if phase:
                    require(tick(block=True)=='HOLD','lost obstruction')
                    rig.idle()
                    restart=rig.ms
                    while True:
                        clear=all(near(changes,leg)>=RADIUS-EPS for leg in plan['legs'])
                        require(clear and rig.monitor.stop,'updated path')
                        status=tick(observed=True)
                        if status=='QUEUED':break
                        require(status=='HOLD' and rig.ms-restart<4000,'release')
                        rig.idle()
                else:require(tick()=='QUEUED','queue')
                last=rig.ms
                for i,item in enumerate(job.route):
                    if rig.ms==last:rig.idle()
                    require(tick()=='ACCEPTED','dispatch')
                    t0=rig.ms
                    result=rig.follow(len(replies),item)
                    if result is None:
                        tick()
                        return 'timeout'
                    if not gc.arrived(*result):
                        cancel()
                        replies.append(dict(**item,start_ms=t0,end_ms=rig.ms-1200,error=result,success=False))
                        return 'off_target'
                    station=item['station']
                    inspect=item['step']['skill']=='inspect'
                    if inspect:
                        if not visits:
                            require(tick()=='RUNNING','pre-exposure tick')
                            if extra:rig.solids(True)
                            signal='occluded' if mode=='occluded' else 'closed' if extra else 'open'
                            sign=dict(ms=rig.ms,signal=signal,samples=[])
                            detector=StationGate()
                            frames=[]
                            for k in range(3):
                                ms=rig.ms
                                pose=rig.states[-1][[0,1,-1]].tolist()
                                frame=optic.render(changes,plan['legs'][0],pose,signal)
                                frames.append(frame)
                                rig.idle(100)
                                if k==1:require(tick()=='RUNNING','exposure tick')
                                req=detector.sample(rig.ms,rig.monitor.stop,ms,frame)
                                sign['samples'].append(dict(ms=ms,pose=pose,sha256=sha256(frame.tobytes()).hexdigest(),**req))
                            np.savez_compressed(folder/'sign.npz',rgb=frames)
                            reading=req['decision'].removeprefix('review_')
                            blocked=near(changes,plan['legs'][1])<RADIUS-EPS
                            sign.update(reading=reading,decision=policy(reading,blocked))
                            rig.idle(100)
                            result=rig.measure(item)
                            require(rig.monitor.stop and gc.arrived(*result),'sign drift')
                        expected='alarm' if (int(site[1:])+station)%4==0 else 'normal'
                        im=gc.panel(expected,1000+int(site[1:])*7+station)
                        got=gc.classify(im)
                        im.save(folder/f'station{station}.png')
                        if got=='unknown':
                            cancel()
                            return 'unreadable'
                        visits.append(dict(station=station,ms=rig.ms,expected=expected,read=got,action=job.active))
                    replies.append(dict(**item,start_ms=t0,end_ms=rig.ms,error=result,success=True,action=job.active))
                    require(tick(report=result[:2])==('STEP_DONE' if i+1<len(job.route) else 'COMPLETED'),'feedback')
                    last=rig.ms
                    if inspect and len(visits)==1:
                        decision=sign['decision']
                        rig.idle()
                        sign['apply_ms']=rig.ms
                        if decision!='go':
                            cancel()
                            if decision=='stop':return 'unconfirmed'
                            plan=replacement(changes,station,plan['order'][1:])
                            if not plan:return 'stopped'
                            interrupted=True
                            break
                if not interrupted:
                    rig.idle(1000)
                    require(rig.monitor.stop,'home')
                    return 'complete' if len(visits)==3 else 'returned'
        raise RuntimeError('transition')
    job=None
    outcome=mission()
    rig.save(folder)
    put(folder/'log.json',dict(site=site,mode=mode,arm=arm,choices=rig.choices,events=events,plans=plans,replies=replies,sign=sign,
        visits=visits,switch=rig.switch,ms=rig.ms,outcome=outcome,offline=True,hardware=False))
    return (arm,site,mode,outcome,rig.ms)

def batch(root,workers,only):
    maps=load()
    todo=only or [(s,m) for m in MODES for s in maps]
    root.mkdir()
    for arm in ('baseline','policy'):(root/arm).mkdir()
    start=time.monotonic()
    failures=[]
    with ProcessPoolExecutor(workers) as pool:
        jobs={pool.submit(simulate,root,s,m,maps[s],a):(a,s,m) for s,m in todo for a in ("baseline","policy")}
        for i,f in enumerate(as_completed(jobs),1):
            try:print(i,round(time.monotonic()-start,1),*f.result(),flush=True)
            except Exception:
                failures.append(jobs[f])
                traceback.print_exc()
    require(not failures,str(failures))

if __name__=='__main__':batch(Path(sys.argv[1]),int(sys.argv[2]),[x.split('_') for x in sys.argv[3:]])
