"""Offline LangGraph missions with measured, phase-dependent loss of connectivity."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

from s2r_coasting import queue as q

mission=q.mission
HERE=q.ROOT/'unit_tests/task_p30w_s2r_lookahead/link'
CASES=('nominal','outbound','pivot','home')
RECONNECT=2000
RESTART=4000
END=7000


def design():
    cfg=q.design()
    reference=q.HERE/'queue/正式/设计.json'
    previous=json.loads(reference.read_bytes())
    q.need(all(previous[k]==v for k,v in cfg.items()),'previous controls')
    controls={s:h for (s,c),h in zip(previous['jobs'],previous['hashes'],strict=True) if c=='nominal'}
    for path in (reference,Path(__file__),HERE/'plan.md'):
        cfg['inputs'][path.relative_to(q.ROOT).as_posix()]=q.sha(path)
    return dict(cfg,nominal_hash=controls,jobs=[[s,c] for s in q.SITES for c in CASES],
                reconnect_ms=RECONNECT,restart_ms=RESTART,end_ms=END)


def matches(case,leg,signed,last,v,omega):
    if leg!=signed:
        return False
    if case=='outbound':
        return leg==1 and v>.15
    if case=='pivot':
        return leg==2 and abs(omega)>.5 and abs(v)<.005
    return case=='home' and leg==3 and last and v>.15


def connected(now,trigger):
    return trigger is None or now>=trigger+RECONNECT


def simulate(scene,case,out):
    """Same calibrated Plant, control and dispatch cadence as patrol30.mission."""
    sid=scene['id']
    job=sid+'-'+case
    seed=int(sid[1:])*100
    counts,tasks=mission.plan(scene)
    plant=mission.Plant(scene['start'],seed)
    db=out/(job+'.db')
    agent=mission.Dispatch(job,':memory:',counts)
    trace,events,receipts,panels=[],[],[],[]
    idx=signed=0
    trigger=started=seen=duplicate=checkpoint=None
    done=False
    try:
        for t in range(0,900000,200):
            leg,target,heading,inspect=tasks[idx]
            stopped=plant.rest>=10
            em=math.dist(target,plant.p)
            ed=abs(math.degrees(mission.wrap(heading-plant.yaw)))
            if trigger is None and not inspect and matches(case,leg,signed,idx==len(tasks)-1,plant.v,plant.omega):
                trigger=t
            if inspect and started is not None and not done and seen is None and stopped and em<=.08 and ed<=5:
                truth='alarm' if (int(sid[1:])+leg)%4==0 else 'normal'
                image=mission.panel(truth,seed*11+leg)
                seen=mission.classify(image)
                name=f'{job}-{leg+1}.png'
                image.save(out/name)
                panels.append(dict(ms=t,station=leg+1,file=name,result=seen,truth=truth,
                                   position=plant.p.copy(),error=em))
            ahead=[a+(b-a)*min(.30,em)/max(em,1.e-6) for a,b in zip(plant.p,target)]
            obs=dict(person=False,visible=seen!='unknown',occupied=False,connected=connected(t,trigger),
                     pose_ok=True,clearance_confirmed=mission.clear(scene,plant.p,ahead,.60))
            if trigger is not None and t==trigger+RESTART:
                # Restart from the actual SQLite backup. No feedback, operator or resume request.
                checkpoint=json.loads(agent._graph.db.execute('select state from sessions').fetchone()[0])
                agent.snapshot(db)
                agent.close()
                agent=mission.Dispatch(job,str(db),counts)
                prev=events[-1]
                duplicate=agent.tick(prev['ms'],prev['stopped'],done=False,**prev['observations'])
            res=agent.tick(t,stopped,done=done,error_m=em,error_deg=ed,**obs)
            events.append(dict(ms=t,truth_person=False,observations=obs,done=done,stopped=stopped,
                               error_m=em,error_deg=ed,**res))
            if done:
                receipts.append([idx,t,em,ed,res['action_id']])
                signed+=int(inspect)
            if res['status']=='ACCEPTED':
                started=t
            if res['index']!=idx:
                q.need(done and res['index']==idx+1,'cursor')
                idx+=1
                started=seen=None
            if res['complete'] or (trigger is not None and t>=trigger+END):
                break
            done=False
            for k in range(10):
                if k%5==0:
                    v,z=plant.request(target,heading,res['permit'] and not inspect)
                plant.step(v,z)
                trace.append([t+20*(k+1),*plant.p,plant.yaw,plant.v,plant.omega,v,z,
                              mission.clearance(scene,plant.p),None])
            if res['permit'] and started is not None and t+200-started>=400 and plant.rest>=10:
                arrived=math.dist(plant.p,target)<=.072 and abs(math.degrees(mission.wrap(plant.yaw-heading)))<=4.8
                done=arrived and (not inspect or seen in ('normal','alarm'))
        if not db.exists():
            agent.snapshot(db)
    finally:
        agent.close()
    result=dict(job=job,id=sid,case=case,seed=seed,ms=t,status=res['status'],reason=res['reason'],
                trigger_ms=trigger,complete=res['complete'],observations=panels,receipts=len(receipts),
                count=len(tasks),checks=len(panels))
    with gzip.open(out/(job+'.json.gz'),'xt') as f:
        json.dump(dict(result=result,events=events,columns=mission.HEADERS,trace=trace,
                       receipts=receipts,tasks=tasks,checkpoint=checkpoint,duplicate=duplicate),
                  f,separators=(',',':'),allow_nan=False)
    return result


def run(args):
    out,scene,legs,case=args
    job=scene['id']+'-'+case
    folder=out/job
    folder.mkdir()
    try:
        with patch.object(mission,'itinerary',lambda s: legs if s==scene else None):
            producer=mission.simulate if case=='nominal' else simulate
            result=producer(scene,case,folder)
        raw=gzip.decompress((folder/(job+'.json.gz')).read_bytes())
        q.need(json.loads(raw)['result']==result,'receipt')
        print(job,result['status'],result['ms'],result['trigger_ms'],flush=True)
        return dict(job=job,raw_sha256=q.digest(raw),error='')
    except Exception as exc:
        print(job,type(exc).__name__,str(exc),flush=True)
        return dict(job=job,raw_sha256=None,error=f'{type(exc).__name__}: {exc}')


def launch(dest,workers):
    q.need(1<=workers<=5,'workers')
    cfg=design()
    dest.mkdir()
    (dest/'设计.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    jobs=[(dest,cfg['maps'][s],cfg['routes'][s],case) for s,case in cfg['jobs']]
    with ProcessPoolExecutor(workers) as workers:
        receipts=list(workers.map(run,jobs))
    (dest/'回执.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2)+'\n')
    q.need(cfg==design(),'source drift')


if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]))
