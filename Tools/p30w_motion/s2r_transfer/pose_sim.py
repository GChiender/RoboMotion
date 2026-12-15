"""P37–P42: perturb pose at navigation, inspection and feedback, preserving physical guards.

The simulation loop follows patrol30.coupled.trial version a4d0c27fefc0.
q and v are true plant state. Only estimates[-1] is fed to the route controller.
The simulator never reads the archived trajectories to choose a command.
"""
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
from .pose import BIAS, CASES, pose_at


def survey():
    return [(s['id'], mode) for mode in CASES for s in unseen()]


def trial(scene, out, lag, sign, calibrate=None):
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
    result.update(wheels=len(seen), contact_issue=' '.join(faults),
                  estimated_pass=bool(circuit.check(result) and len(seen)==4 and not faults))
    doc = dict(result=result,tasks=tasks,events=events,feedback=replies)
    write(out/(sid+'.json'),doc)
    np.savez_compressed(out/(sid+'.npz'),plant=state,command=commands,requested=targets,
                        mit=joints,axis=w.actor.driver.walk.names,warm_rates=warm,
                        warm_pose=history[:80],raw=raw,estimate=estimates)
    return result


def compare(src, dst, sid):
    prior = src/'center/mu_100'
    orig = json.loads((prior/f'{sid}.json').read_text())
    now = json.loads((dst/f'{sid}.json').read_text())
    for key in ('tasks','events','feedback'):
        require(orig[key]==now[key], 'zero changed '+key)
    require(all(now['result'][k]==v for k,v in orig['result'].items()), 'zero changed summary')
    with np.load(prior/f'{sid}.npz') as a, np.load(dst/f'{sid}.npz') as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name])
        return list(a.files)


def work(args):
    scene, mode, src, root, calibrate = args
    dst = root/mode
    sid = scene['id']
    result = trial(scene, dst, *CASES[mode], calibrate=calibrate)
    matched = compare(src, dst, sid) if mode=='zero' else []
    print(mode,sid,result['reason'],result['accepted'],result['actions'],result['trip_ms'],flush=True)
    return dict(mode=mode,id=sid,matched=matched,trajectory=sha(dst/f'{sid}.npz'),
                decision=sha(dst/f'{sid}.json'))


def run(src, lock, root, calibrate=None):
    src = src.resolve()
    ref = json.loads((src/'center/plan.json').read_text())['inputs']
    require(sha(lock)==ref['frozen42.sha256'], 'frozen source list')
    for entry in lock.read_text().splitlines():
        digest, name = entry.split(maxsplit=1)
        require(sha(Path(name))==digest,'changed source '+name)
    layouts = unseen()
    require(sha(src/'layouts.json')==ref['layouts.json'] and
            json.loads((src/'layouts.json').read_text())==layouts,'map changed')
    with (src.parent/'巡检索引/整圈96.csv').open(encoding='utf-8-sig') as f:
        catalog = {r['layout']:r for r in csv.DictReader(f) if r['split']=='new' and
                   r['variant']=='center' and float(r['mu'])==1.}
    for s in layouts:
        r = catalog[s['id']]
        p = src/'center/mu_100'/f"{s['id']}.npz"
        require(sha(p)==r['trajectory_sha256'] and sha(p.with_suffix('.json'))==r['decision_sha256'],
                'reference changed')
    root.mkdir()
    modes = ['mix_plus','mix_minus'] if calibrate else list(CASES)
    for mode in modes:
        (root/mode).mkdir()
    files = [Path(__file__),Path(__file__).with_name('pose.py')]
    if calibrate:
        files.append(Path(__file__).with_name('pose_dock.py'))
    write(root/'plan.json',dict(source=str(src),lock=str(lock),reference=ref,inputs=catalog,
          code={f.name:sha(f) for f in files},mu=1.,poses='warm_pose -1580:20:0, raw/estimate 0:20:end',
          bias_m_deg=BIAS,controller_period_ms=20,calibration=bool(calibrate),cases={k:CASES[k] for k in modes}))
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = []
        for phase in [['zero'],[m for m in modes if m!='zero']] if not calibrate else [modes]:
            items = [(s,k,src,root,calibrate) for k in phase for s in layouts]
            results.extend(pool.map(work,items))
    write(root/'runs.json',results)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
