"""Replay every archived delivery through a new stationary mission from first full result."""
import json,sys
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from math import hypot,cos,sin,pi
from s2r_rgb.inputs import require,jsonl,lines,write,sha
from s2r_recheck.rgb_report import csv_write
from s2r_cycle.rooms import coupled,body,extra,integrate
from s2r_cycle.outage import quiet
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_rgb.physical import first_move
from .rgb_gate import Gate,METHODS,MS,STEP,TTL
from .rgb_source import sources,TAGS


def cold(job):
    out,scene,tag,method,clip,faults=job
    name=scene['id']+'-'+method+'-'+tag
    counts,tasks=coupled.plan(scene)
    _,goal,h,_=tasks[0]
    t0=clip[0]['ready_ns']
    t1=clip[-1]['ready_ns']
    gate=Gate(clip,method,[(e['at_ns'],e['kind']) for e in faults if e['at_ns']>=t0])
    w,_=body.install(scene)
    w.actor=body.PatrolModes(w)
    v,q=w.data.qvel,w.data.qpos
    rates=[];cmd=np.zeros(3)
    for _ in range(80):
        _,hit=integrate(w,cmd)
        require(hit is None,'initial contact')
        rates.append((hypot(*v[:2]),abs(v[5])))
    start=np.r_[q[:7],v[:6],q[w.qi],v[w.vi]]
    watch=GPTWatch()
    events=[];plants=[];req=[];sent=[];mit=[]
    permits=[];vetoes=[];overlap=[]
    with closing(coupled.Dispatch(name,':memory:',counts)) as graph:
        for i in range((t1-t0+STEP-1)//STEP+1):
            t=i*20
            proof=bool(coupled.clear(scene,list(q[:2]),list(q[:2]+.22*np.array([cos(h),sin(h)])),.60))
            require(proof,'no independent clearance')
            d=gate.tick(t0+i*STEP,proof)
            stopped=quiet(rates)
            result=graph.tick(t,stopped,person=d['person'],occupied=d['block'],healthy=not d['invalid'],
                          visible=bool(d['admit'] or d['person'] or d['block']),connected=watch.check(t,t),
                          clearance_confirmed=d['admit'] and proof)
            events.append(dict(t=t,stopped=stopped,observation=d,reply=result))
            if result['permit']:
                permits.append(t);overlap.append(max(d['age_ns']+STEP-TTL,0))
            if not d['admit']:vetoes.append(t)
            target=first_move(w,scene,goal,h,result['permit'])
            cmd+=np.clip(np.asarray(target)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            action,hit=integrate(w,cmd)
            require(hit is None and q[2]>.25 and 2*(q[4]**2+q[5]**2)<1-cos(pi/4),'contact or tilt')
            rates.append((hypot(*v[:2]),abs(v[5])))
            plants.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            req.append(target);sent.append(cmd.copy());mit.append(action)
    require(gate.i==576 and gate.j==len(gate.alarms) and gate.k==len(gate.faults),'undelivered event')
    with (out/(name+'.npz')).open('xb') as fp:
        np.savez_compressed(fp,plant=plants,request=req,command=sent,mit=mit,axis=w.actor.driver.walk.names,
                         initial=start,warm=rates[:80])
    lines(out/(name+'.jsonl'),events)
    after=events[vetoes[0]//20:]
    return dict(id=scene['id'],tag=tag,method=method,start_ns=t0,steps=len(events),received=gate.i,
            first_alarms=gate.j,telemetry=gate.k,permits=len(permits),first_permit=permits[0] if permits else None,
            first_veto=vetoes[0],permits_after=sum(t>=vetoes[0] for t in permits),
            held=sum('STOP' in e['reply']['effects'] for e in after),after=len(after),
            reused=sum(bool(e['reply']['permit'] and not e['observation']['full']) for e in events),
            overlap_ns=sum(overlap),requested=int(np.any(req,axis=1).sum()),nonzero=int(np.any(sent,axis=1).sum()),
            peak_m=float(np.max(np.linalg.norm(np.asarray(plants)[:,:2]-start[:2],axis=1))),
            peak_mps=max(r[0] for r in rates[80:]),quiet=quiet(rates))


def run(lab,out):
    schedules,faults,meta=sources(lab,out.parent)
    require(all(json.loads(json.dumps(schedule))==jsonl(out/(tag+'.jsonl')) for tag,schedule in schedules.items()),'changed')
    folder=out/'cold'
    folder.mkdir(exist_ok=True)
    require(not any(folder.iterdir()), "non-empty output")
    jobs=[(folder,extra()[0],tag,m,schedules[tag],faults) for tag in TAGS for m in METHODS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for row in pool.map(cold,jobs):
            print(row,flush=True);rows.append(row)
    write(out/'cold.json',dict(sha256=sha(Path(__file__)),results=rows))
    csv_write(out/'cold.csv',rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
