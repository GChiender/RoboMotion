"""In-process, offline MuJoCo experiment. The audit reads the delivered packets separately."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math
import sys

import numpy as np
from s2r_provenance import fixture, trials, window
from s2r_provenance.trials import m
from . import recover

PLAN=m.g.ROOT/'unit_tests/task_p30w_s2r_mission/recover/plan.md'


def jobs():
    return [('meter','clean',0,'P09','sr9')]+[
        (arm,v,amp,s,d)
        for v in ('restamp','cofreeze') for s in ('P04','P42') for d in ('sr9','fit1')
        for amp in (0,200) for arm in ('baseline','meter','shared')
        if arm!='shared' or v=='cofreeze']


def inject(x,elapsed,um):
    return round(float(x)+um*1.e-6*math.sin(math.tau*elapsed/2000),6)


def location(out,job):
    arm,mode,um,site,model=job
    return out/arm/f'{mode}_{um}'


def simulate(args):
    root,maps,cam,job=args
    arm,mode,um,site,model=job
    out=location(root,job)
    normal=mode=='clean'
    sim=m.sim
    center=tuple(float(v)/2 for v in maps[site]['size'])
    seed=2000+int(site[1:])
    cap=fixture.Capture(np.asarray(center),mode,seed)
    cross=recover.Cross(center)
    old=window.Pending(4)
    readings=[]
    delayed={}
    alarm=window_alarm=None

    class Meter(sim.Sensors):
        def update(self,t,w,monitor,goal,trigger):
            nonlocal alarm,window_alarm
            start=not normal and monitor.blocked and t-monitor.block_at==2000
            position=w.data.qpos[:7]
            source=sim.packet
            def disturbed(world):
                x,y,h,gz=source(world)
                if cap.trigger is not None and um:
                    x=inject(x,t-cap.trigger,um)
                return x,y,h,gz

            xy=disturbed(w)[:2]
            witness=cap.tick(t,xy,position,start)
            pos=position
            if arm=='shared' and cap.trigger is not None:
                # Deliberate violation of source independence at the generator.
                pos=cap.oldest.copy()
                pos[0]=inject(pos[0],t-cap.trigger,um)
            seq=len(readings)
            delayed[t+40]=recover.measure(pos,center,seq,t)
            packet=delayed.pop(t,None)
            veto=cross.step(t,xy,packet)
            if veto and alarm is None:
                alarm=t
            if old.step(t,xy,monitor.blocked,monitor.since) and window_alarm is None:
                window_alarm=t
            readings.append(dict(t=t,local=xy,payload=packet,issue=veto,margin=cross.margin,
                                 stereo=witness,window=old.fault,blocked=monitor.blocked,
                                 since=monitor.since,prior=monitor.fault))
            if arm!='baseline':
                if witness:
                    monitor.trip('witness_'+witness)
                if veto:
                    monitor.trip('range_'+veto)
            if cap.trigger is None or not um:
                return super().update(t,w,monitor,goal,trigger)
            with patch.object(sim,'packet',disturbed):
                return super().update(t,w,monitor,goal,trigger)

    with patch.object(sim,'Sensors',Meter), patch.dict(trials.world.MATERIAL,{'common':(.24,1000)}), \
            m.scenario('lens' if normal else 'late'):
        entry=m.routes.old.run((out/'45',cam,site,'DW',model,'normal' if normal else 'common'))
    row=entry['row']
    folder=out/'45'/entry['trial']/row['folder']
    cap.save(folder/'witness.npz')
    m.require(cap.trigger==row['onset'],'trigger mismatch')
    raw=folder/'ranges.jsonl'
    import json
    with raw.open('x') as f:
        for reading in readings:
            f.write(json.dumps(reading,separators=(',',':'),allow_nan=False)+'\n')
    info=dict(job=job,entry=entry,center=center,source=m.sha(raw),alarm=alarm,
              reason=cross.fault,window_alarm=window_alarm,stereo_alarm=cap.alarm,
              stereo_issue=cap.gate.fault,witness=m.sha(folder/'witness.npz'),seed=seed,
              seen=cap.gate.seen)
    m.write(out/f'{site}_{model}.json',info)
    print(job,alarm,row['release'],row['reason'],flush=True)
    return info


def code():
    return {str(f.relative_to(m.g.ROOT)):m.sha(f) for f in
            (PLAN,PLAN.with_name('geometry.md'),Path(__file__),Path(recover.__file__),Path(window.__file__))}


def inputs(base):
    root=base.parent
    cam=root/'本台图像时序01'
    maps,meta=trials.inputs(root.parent/'备份/全场母源.npz',root/'动静切换01',
                            cam,root/'独立滑移01',base)
    return maps,meta,cam


def main(base,out,n):
    maps,meta,cam=inputs(base)
    out.mkdir()
    tasks=jobs()
    m.write(out/'冻结.json',dict(**meta,code=code(),prior=trials.PRIOR,
            generated=trials.files(),world=m.files('late'),jobs=tasks))
    for task in tasks:
        case='normal' if task[1]=='clean' else 'common'
        p=location(out,task)/'45'/case/case/'bounded'
        if not p.exists():
            (p/'DW/ramp').mkdir(parents=True)
            m.write(p/'地图.json',maps)
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(simulate,[(out,maps,cam,task) for task in tasks]))
    m.write(out/'运行.json',rows)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
