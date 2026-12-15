"""Fixed-world counterfactual derived from s2r_transfer.pose_sim.trial, isolated simulation."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from math import cos, sin, dist, degrees, hypot
from pathlib import Path
import sys

import numpy as np

from s2r_cycle.rooms import integrate
from patrol30.coupled import (Dispatch, PatrolModes, approach, arrived, classify, clear,
                              clearance, deviated, heading, install, panel, plan, wrap)
from s2r_rgb import circuit, terrain, variant
from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from s2r_transfer.pose import pose_at



from .grade import Probe,ramp,NAMES
from .grade_wait import EXTRA,prepare
from .grade_brake import TERRAINS,limit,PRIOR
FROZEN='5e7e908a773e4ac887e0078fd9a4e5ef117b9fbe3f6edc66258315d1f53965a5'


def gate(speed,distance,inspection):
    return bool(speed>.135 and distance>.75 and not inspection)


def trial(scene, out, case, cap, reference):
    lag=sign=0
    calibrate=None
    inject = True
    deg,band=EXTRA[case]
    w,_=ramp(scene,deg)
    probe=Probe(w,scene,deg,band)
    actor,initial=prepare(w,probe)
    ids=probe.ids
    seen = set()
    faults = []
    history, estimates, raw = [], [], []
    correction = None

    def step(w, cmd):
        mit, hit = probe.step(w, cmd)
        history.append(w.data.qpos[:7].copy())
        try:
            seen.update(probe.validate())
        except ValueError as exc:
            if not faults:
                faults.append(str(exc))
        return mit, hit

    def update():
        nonlocal correction
        estimate = pose_at(history, lag, sign)
        raw.append(estimate)
        if calibrate:
            if correction is None:
                correction = calibrate(scene['start'], estimate)
            estimate = correction(estimate)
        estimates.append(estimate)

    trip=None
    sid=scene['id'];counts,tasks=plan(scene)
    a=Dispatch(sid+'-body',':memory:',counts)
    w.actor=actor
    q=w.data.qpos;v=w.data.qvel
    zero=[0.,0.,0.]
    warm=[]
    for _ in range(80):
        _,hit=step(w,zero)
        if hit:raise ValueError('initial contact')
        warm.append((hypot(*v[:2]),abs(v[5])))
    update()
    state=[];commands=[];targets=[];joints=[];vel_history=warm.copy();events=[];replies=[];images=[]
    idx=0;cmd=np.zeros(3);last=None;phase=0;event=None;hit=None
    failures=[];complete=False;reason='timeline_limit';finished=None
    stop_time=None;resume=None;stop_distance=None;gap=1.e4;inp=None;alarm=False
    for t in range(0,900000,200):
        i,goal,h,inspect=tasks[idx]
        pos=dist(estimates[-1][:2],goal);ang=abs(degrees(wrap(h-heading(estimates[-1]))))
        peak=max((a for a,b in vel_history[-25:]),default=0.)
        rate=max((b for a,b in vel_history[-25:]),default=0.)
        stopped=bool(peak<=.01 and rate<=.05)
        if t==reference['at_ms']:
            event=t
            start=q[:2].copy()
            origin=reference['xy']
            theta=reference['heading']
        age=t-event if event is not None else -1
        occ=0<=age<2200
        hidden=600<=age<1000
        enter=math.atan2(goal[1]-q[1],goal[0]-q[0])
        ahead=(q[0]+.24*cos(enter),q[1]+.24*sin(enter))
        distance_ok=clear(scene,list(q[:2]),ahead,.60) and (age<0 or abs((age-1100)*.00085)>.84)
        if event is not None and stop_time is None and stopped:
            stop_time=age;stop_distance=dist(start,q[:2])
        if inspect and last is not None and inp is None and stopped and arrived(pos,ang,peak,rate):
            truth='alarm' if (int(sid[1:])+i)%4==0 else 'normal'
            frame=panel(truth,1000+int(sid[1:])*7+i)
            name=sid+f'-{i+1}.png'
            inp=classify(frame)
            images.append(dict(file=name,ms=t,station=i+1,predicted=inp,expected=truth,action_id=last))
        done=bool(last and (not inspect or inp in ('normal','alarm')) and phase>=1500 and stopped)
        if done and not arrived(pos,ang,peak,rate):
            failures.append(dict(index=idx,em=pos,ed=ang))
        signal=dict(visible=not hidden and inp!='unknown',person=occ and not hidden,clearance_confirmed=distance_ok)
        if trip is not None:
            signal['healthy']=False
            done=False
        r=a.tick(t,bool(stopped),done=done,error_m=float(pos),error_deg=float(ang),**signal)
        if done:
            replies.append(dict(index=idx,ms=t,pos=pos,ang=ang,velocity=peak,omega=rate,id=last,
                                accepted=r['status'] in ('STEP_DONE','COMPLETED')))
            last=None
        events.append(dict(ms=t,requested=idx,signal=signal,truth=occ,stop=stopped,done=done,em=pos,ed=ang,**r))
        if r['complete']:
            complete=True;reason=r['reason'];break
        if r['status']=='REVIEW':
            reason=r['reason']
            if finished is None:finished=t
            if t-finished>=600 and stopped:break
        if r['index']!=idx:
            idx=r['index'];phase=0;inp=None
        if r['status']=='ACCEPTED':last=r['action_id'];phase=0
        if age>=2200 and resume is None and r['permit']:resume=age-2200
        enabled=r['permit'] and not inspect
        if occ and enabled:raise RuntimeError('unexpected permission during crossing')
        for j in range(10):
            prev=tasks[idx-1][1] if idx else scene['start']
            if trip is None and (deviated(prev,tasks[idx][1],q) or clearance(scene,q[:2])<.67):
                trip=t+20*j
            permit = enabled and phase==0 and trip is None
            desired = approach(estimates[-1], goal, h, permit)
            if cap<200:desired=limit(desired,cap)
            if permit and any(desired):
                desired = variant.adjust('center', estimates[-1], goal, h, prev, desired)
            if r['permit'] and not any(desired):phase+=20
            if not r['permit']:phase=0
            cmd+=np.clip(np.asarray(desired)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            mit,hit=step(w,cmd)
            update()
            speed=hypot(v[0],v[1])
            vel_history.append((speed,abs(v[5])))
            state.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            commands.append(cmd.copy());targets.append(desired);joints.append(mit)
            if occ:
                off=(age+20*(j+1)-1100)*.00085
                pp=(origin[0]+1.16*cos(theta)-off*sin(theta),origin[1]+1.16*sin(theta)+off*cos(theta))
                gap=min(gap,dist(pp,q[:2])-.826)
            if hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1-math.cos(math.pi/4):
                reason='collision' if hit else 'unstable';break
        if reason in ('collision','unstable'):break
    a.close()
    result=dict(id=sid,complete=complete,reason=reason,sim_s=len(state)*.02,actions=len(tasks),receipts=len(replies),trip_ms=trip,
        accepted=sum(m['accepted'] for m in replies),checks=len(images),images=images,home_error=dist(scene['start'],q[:2]),
        trigger_ms=event,stop_ms=stop_time,stop_m=stop_distance,resume_after_clear_ms=resume,
        min_person_gap_m=gap if event is not None else None,collision=hit,refused=failures,
        max_position=max([m['pos'] for m in replies],default=None),max_angle=max([m['ang'] for m in replies],default=None))
    result['passed']=bool(complete and len(images)==3 and all(m['expected']==m['predicted'] for m in images)
         and result['accepted']==len(tasks) and not hit and not failures and gap>0 and
         (not inject or (stop_time is not None and stop_time<=2200 and resume is not None and resume>=2000)))
    result.update(wheels=len(seen), contact_issue=' '.join(faults),
                  estimated_pass=bool(circuit.check(result) and len(seen)==4 and not faults))
    doc = dict(result=result,tasks=tasks,events=events,feedback=replies)
    write(out/(sid+'.json'),doc)
    np.savez_compressed(out/(sid+'.npz'),plant=state,command=commands,requested=targets,
                        mit=joints,axis=w.actor.driver.walk.names,warm_rates=warm,
                        warm_pose=history[:80],raw=raw,estimate=estimates)
    with (out/(sid+'.contact.npz')).open('xb') as f:
        np.savez_compressed(f,load=probe.load,mu=probe.mu,zone_x=probe.x,centers=probe.positions,
                normal=probe.n,origin=probe.origin,elapsed=probe.elapsed,legs=NAMES,initial=initial)
    return result


def job(args):
    s,key,v,ref,root=args
    sid=s['id']
    target=root/(f'v{v}_'+key)
    r=trial(s,target,key,v,ref)
    print(target.name,sid,r['reason'],r['stop_ms'],r['accepted'],flush=True)
    return dict(case=target.name,id=sid,speed=v,terrain=key,
                files={p.name:sha(p) for p in target.glob(sid+'.*')})


def run(src,speeds,root):
    require(sha(src/'SHA256SUMS')==PRIOR and sha(speeds/'frozen.json')==FROZEN,'source')
    recipe=json.loads((speeds/'frozen.json').read_text())['best']
    layout=unseen()[2:]
    old=src/'加长预热'
    manifest={(a['case'],a['id']):a for a in json.loads((old/'runs.json').read_text())}
    root.mkdir()
    schedule={}
    jobs=[]
    for key in TERRAINS:
        values=[200,recipe['up' if key.startswith('up') else 'down']['speed']]
        for v in values:(root/(f'v{v}_'+key)).mkdir()
        for s in layout:
            sid=s['id']
            folder=old/key
            for name,digest in manifest[(key,sid)]['files'].items():
                require(sha(folder/name)==digest,'changed archive')
            doc=json.loads((folder/(sid+'.json')).read_text())
            t=doc['result']['trigger_ms']
            with np.load(folder/(sid+'.npz')) as f:q=f['plant'][t//20-1]
            require(t%200==0 and t>0 and gate(hypot(*q[7:9]),dist(q[:2],doc['tasks'][0][1]),False),'source crossing')
            mark=dict(at_ms=t,xy=q[:2].tolist(),heading=heading(q))
            schedule[key+'_'+sid]=mark
            jobs.extend((s,key,v,mark,root) for v in values)
    write(root/'plan.json',dict(original=PRIOR,frozen=FROZEN,script=sha(Path(__file__)),
           schedule=schedule,workers=8,validation='first segment true speed > .135, remaining distance > .75'))
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(job,jobs))
    write(root/'runs.json',results)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
