"""Frozen pose_sim trial loop plus explicit stop, re-evidence, cancellation and revision.
All physics continues through the long wait. No pre-recorded commands enter the plant.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from math import cos, sin, dist, degrees, hypot
from pathlib import Path
import sys

import numpy as np

from s2r_cycle.rooms import integrate
from patrol30.coupled import (PatrolModes, approach, arrived, classify, clear,
                              clearance, deviated, heading, install, panel, plan, wrap)
from s2r_rgb import circuit, terrain, variant
from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from s2r_transfer.pose import LAG
from .recover import CASES, FAULT, Reference, Supervisor


def trial(scene,out,case,sign):
    sensor = Reference(20261212+int(scene['id'][1:]),case)
    calibrate = sensor.correction
    inject = True
    w, _ = install(scene)
    ids = terrain.surface(w, 1.)
    seen = set()
    faults = []
    history, estimates, raw = [], [], []
    correction = None

    def step(w, cmd):
        mit, hit = integrate(w, cmd)
        history.append(w.data.qpos[:7].copy())
        try:
            seen.update(terrain.validate_contact(w, 1., ids))
        except ValueError as exc:
            if not faults:
                faults.append(str(exc))
        return mit, hit

    def update():
        nonlocal correction
        estimate = sensor.observe(history, LAG, sign)
        raw.append(estimate)
        if calibrate:
            if correction is None:
                correction = calibrate(scene['start'], estimate)
            estimate = correction(estimate)
        estimates.append(estimate)

    trip=None
    sid=scene['id'];counts,tasks=plan(scene)
    a=Supervisor(scene,counts,tasks,sensor)
    w.actor=PatrolModes(w)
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
        if inject and event is None and not inspect and hypot(*v[:2])>.135 and dist(q[:2],goal)>.75:
            event=t;start=q[:2].copy();theta=heading(q)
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
        r=a.tick(t,bool(stopped),idx,estimates[-1],done,float(pos),float(ang),signal)
        if done:
            replies.append(dict(index=idx,ms=t,pos=pos,ang=ang,velocity=peak,omega=rate,id=last,
                                accepted=r['status'] in ('STEP_DONE','COMPLETED')))
            last=None
        events.append(dict(ms=t,requested=idx,signal=signal,truth=occ,stop=stopped,done=done,em=pos,ed=ang,**r))
        if r['complete']:
            complete=True;reason=r['reason'];break
        if t==FAULT:
            last=None
            phase=0
            inp=None
        if a.state in ('review','cancelling','closed'):
            if t>=305000 or trip is not None:
                reason='held_for_review' if trip is None else 'path_guard'
                if stopped: break
        elif r['status']=='REVIEW':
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
                pp=(start[0]+1.16*cos(theta)-off*sin(theta),start[1]+1.16*sin(theta)+off*cos(theta))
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
    # A refused same-tick old receipt never contributes to completed actions.
    result.update(wheels=len(seen), contact_issue=' '.join(faults),
                  estimated_pass=bool(result['passed'] and trip is None and result['max_position']<=.08 and
                  result['max_angle']<=5 and len(seen)==4 and not faults and a.state=='revision'))
    doc = dict(result=result,tasks=tasks,events=events,feedback=replies,
               recovery=a.info,received=sensor.references,used=sensor.used,
               pair_valid=sensor.pair_ok,case=case,sign=sign)
    write(out/(sid+'.json'),doc)
    np.savez_compressed(out/(sid+'.npz'),plant=state,command=commands,requested=targets,
                        mit=joints,axis=w.actor.driver.walk.names,warm_rates=warm,
                        warm_pose=history[:80],raw=raw,estimate=estimates)
    return result


def jobs():
    maps=unseen()
    return [(s,'confirmed',sign) for sign in (1,-1) for s in maps]+[
        (next(s for s in maps if s['id']=='P40'),case,1) for case in CASES[1:]]


def once(item):
    root,s,case,sign=item
    folder=root/case/('sparse_plus' if sign==1 else 'sparse_minus')
    sid=s['id']
    r=trial(s,folder,case,sign)
    doc=json.loads((folder/f'{sid}.json').read_text())
    print(sid,case,sign,r['reason'],r['accepted'],r['actions'],r['trip_ms'],doc['recovery'].get('replan_ms'),flush=True)
    return dict(layout=sid,case=case,sign=sign,folder=folder.relative_to(root).as_posix(),
                trajectory=sha(folder/f'{sid}.npz'),decision=sha(folder/f'{sid}.json'))


def run(prior,root):
    from s2r_transfer import pose_timeout
    from patrol30.dispatch import _AGENT
    stage=json.loads((prior/'plan.json').read_text())
    require(sha(Path(pose_timeout.__file__))==stage['code'],'timeout code changed')
    versions=json.loads((Path(stage['previous'])/'plan.json').read_text())
    motion = Path(__file__).resolve().parents[1]
    for name,digest in versions['code'].items():
        require(sha(motion/'s2r_transfer'/name)==digest,'prior version')
    lock=Path('unit_tests/task_p30w_s2r_rgb/main/frozen42.sha256')
    require(sha(lock)==versions['reference']['frozen42.sha256'],'source manifest')
    for row in lock.read_text().splitlines():
        digest,name=row.split(maxsplit=1)
        require(sha(Path(name))==digest,'frozen controller')
    codes = [Path(__file__),Path(__file__).with_name('recover.py'),motion/'s2r_rgb/unseen.py',
             *[_AGENT/f'{name}.py' for name in ('engine','interlocks','protocol','router')]]
    root.mkdir()
    for s,c,k in jobs():
        (root/c/('sparse_plus' if k==1 else 'sparse_minus')).mkdir(parents=True,exist_ok=True)
    write(root/'plan.json',dict(prior=str(prior.resolve()),prior_runs=sha(prior/'runs.json'),
          code={str(p):sha(p) for p in codes},frozen=versions['reference'],policy='long60',
          profile='P30W',mu=1.,delay_ms=120,reference_period_ms=60000,pair_ms=[300000,301000],
          distance_pair_m=.03,angle_pair_deg=1.,innovation_m=.10,innovation_deg=5.,
          clearance_ms=2000,confirmation='simulated only, bound to action, cursor and reference',
          jobs=[(s['id'],c,k) for s,c,k in jobs()]))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(once,[(root,*i) for i in jobs()]))
    write(root/'runs.json',rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
