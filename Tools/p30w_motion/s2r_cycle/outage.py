"""Synthetic transport failures during an authorized, simulated first segment."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from math import hypot,dist,cos,sin
from contextlib import closing
import numpy as np
from s2r.identify import write
from s2r.assess import table
from .rooms import integrate,scenes,extra,body,coupled,sha


def quiet(rates):
    v=np.array(rates[-25:])
    return bool(v.shape==(25,2) and np.all(abs(v)<=[.01,.05]))


def stays(start,requested,status):
    return bool(0<=start<len(requested) and not np.any(requested[start:]) and
                status and all(s=='REVIEW' for s in status))


def run_one(args):
    from .dispatch_watch import GPTWatch
    s,source,folder=args
    sid=s['id']
    name=sid+'_'+source
    counts,tasks=coupled.plan(s)
    _,goal,h,inspect=tasks[0]
    if inspect:raise ValueError('first segment must navigate')
    w,_=body.install(s)
    w.actor=body.PatrolModes(w)
    v,q=w.data.qvel,w.data.qpos
    cmd=np.zeros(3)
    speeds=[]
    for _ in range(80):
        _,hit=integrate(w,cmd)
        if hit:raise ValueError('warm-up collision')
        speeds.append((hypot(*v[:2]),abs(v[5])))
    trip=detect=stop=heartbeat=None
    events=[];req=[];sent=[];traj=[];targets=[]
    watch=GPTWatch()
    fault=None
    with closing(coupled.Dispatch(sid+'-'+source,':memory:',counts)) as a:
        for t in range(0,18000,200):
            if trip is None and hypot(*v[:2])>.135 and dist(q[:2],goal)>.75 and cmd[0]>.1:
                trip=t
                start=q[:2].copy()
                rate=hypot(*v[:2])
            absent=trip is not None and t-trip<800
            if not absent:heartbeat=t
            ok=watch.check(t,heartbeat,gpt_ok=not (source=='down' and absent),connected=True)
            if not ok and detect is None:detect=t
            stopped=quiet(speeds)
            r=a.tick(t,stopped,connected=ok,clearance_confirmed=True)
            events.append(dict(t=t,heartbeat=heartbeat,absent=absent,ok=ok,stopped=stopped,
                     status=r['status'],effects=r['effects'],permit=r['permit'],reason=r['reason']))
            if detect is not None and stopped and stop is None:stop=t
            if trip is not None and t-trip>=4000:break
            for _ in range(10):
                if coupled.deviated(s['start'],goal,q) or coupled.clearance(s,q[:2])<.67:
                    fault='route'
                target=coupled.approach(q,goal,h,r['permit'] and not fault)
                cmd+=np.clip(np.asarray(target)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
                mit,hit=integrate(w,cmd)
                speeds.append((hypot(*v[:2]),abs(v[5])))
                req.append(target);sent.append(cmd.copy());targets.append(mit)
                traj.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
                if hit or q[2]<.25 or 2*(q[4]**2+q[5]**2)>1-cos(np.pi/4):
                    fault='contact_or_unstable'
                if fault:break
            if fault:break
    if trip is None or detect is None:
        raise ValueError(name+' did not exercise moving outage')
    positions=np.array(traj)[:,:2]
    after=[e for e in events if e['t']>=detect]
    def move(a):
        return float(np.max(np.linalg.norm(positions[a//20:]-positions[a//20-1],axis=1)))
    nz=np.flatnonzero(np.any(np.array(sent)[detect//20:]!=0,axis=1))
    passed=bool(not fault and detect-trip==(0 if source=='down' else 200)
             and stays(detect//20,req,[e['status'] for e in after])
             and all(not e['permit'] and 'STOP' in e['effects'] for e in after)
             and any(not e['absent'] for e in after) and stop is not None
             and all(e['stopped'] for e in after if e['t']>=stop)
             and stop-detect<=2200 and quiet(speeds))
    row=dict(id=sid,case=source,failed_at_ms=trip,detected_ms=detect-trip,initial_speed=rate,
        stop_after_detect_ms=(stop-detect if stop is not None else None),
        stop_after_loss_ms=(stop-trip if stop is not None else None),
        slew_tail_ms=int((nz[-1]+1)*20) if len(nz) else 0,
        peak_from_loss_m=move(trip),peak_from_detect_m=move(detect),
        reason=watch.reason,fault=fault,passed=passed)
    write(folder/(name+'.json'),dict(result=row,events=events))
    with (folder/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,plant=traj,request=req,command=sent,mit=targets,axis=w.actor.driver.walk.names)
    return row


def run(folder,ids=()):
    from . import dispatch_watch
    layouts=[s for s in scenes()+extra() if not ids or s['id'] in ids]
    if len(layouts)!=(len(ids) if ids else 36):raise ValueError('incomplete layouts')
    folder.mkdir(parents=True)
    write(folder/'plan.json',dict(sources={p.name:sha(p) for p in (Path(__file__),
              Path(dispatch_watch.__file__),Path(__file__).with_name('rooms.py'),
              Path(coupled.__file__),Path(body.__file__))},sample_ms=20,decision_ms=200,
              timeout_ms=200,restore_ms=800,observe_ms=4000,review_required=True,
              max_stop_after_detection_ms=2200,simulated=True))
    with ProcessPoolExecutor(max_workers=min(12,2*len(layouts))) as pool:
        rows=list(pool.map(run_one,((s,k,folder) for s in layouts for k in ('down','silent'))))
    table(folder,'逐次停车.csv',rows[0].keys(),[r.values() for r in rows])
    write(folder/'results.json',rows)
    for k in ('down','silent'):
        group=[r for r in rows if r['case']==k]
        print(k,len(group),sum(r['passed'] for r in group),
             {name:max(r[name] or 0 for r in group) for name in ('detected_ms','stop_after_detect_ms',
                      'stop_after_loss_ms','slew_tail_ms','peak_from_loss_m','peak_from_detect_m')})
        print([r for r in group if not r['passed']][:2])


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
