"""Local, accelerated-time MuJoCo and Agent dispatch. No actuators or network."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from math import hypot, dist, cos, sin, pi
from pathlib import Path
import sys, json
import numpy as np
import mujoco
from s2r_cycle.rooms import body, coupled, extra, integrate
from s2r_cycle.outage import quiet
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_rgb.inputs import require,sha,write,lines
from s2r_rgb.physical import first_move
from s2r_recheck.rgb_report import csv_write
from .rgb_gate import METHODS,Gate,MS,STEP,TTL
from .rgb_source import sources

# The first real pair can arrive while braking. All following deliveries remain in the log.
CASES=dict(initial=0,imu=8,obstacle=23,person=24,mit=65,uncertain=134,late=142,
           loss=0,norange=0)
ROOT=Path(__file__).resolve().parents[3]
DURATION=3300


def trial(job):
    folder,scene,method,case,clip,faults=job
    tag=scene['id']+'-'+method+'-'+case
    t0=clip[0]['stamp_ns']
    if case=='loss':clip=clip[1:]  # first pair suppressed from both delivery paths
    gate=Gate(clip,method,[(x['at_ns'],x['kind']) for x in faults if x['at_ns']>=t0],t0)
    counts,tasks=coupled.plan(scene)
    _,goal,h,inspect=tasks[0]
    require(not inspect,'unexpected first action')
    w,_=body.install(scene)
    w.actor=body.PatrolModes(w)
    v,q=w.data.qvel,w.data.qpos
    cmd=np.zeros(3)
    def state():
        return np.r_[q[:7],v[:6],q[w.qi],v[w.vi]]
    rates=[]
    for _ in range(80):
        _,hit=integrate(w,cmd)
        require(hit is None,'initial contact')
        rates.append((hypot(*v[:2]),abs(v[5])))
    warm=state()
    trigger=stop=stable=None
    events=[];plants=[];requests=[];commands=[];mit=[]
    watch=GPTWatch()
    with closing(coupled.Dispatch(tag,':memory:',counts)) as graph:
        for t in range(0,18000,20):
            if trigger is None and t%200==0 and rates[-1][0]>.135 and cmd[0]>.10 and dist(q[:2],goal)>.75:
                trigger=t
            age=None if trigger is None else t-trigger
            if age==DURATION:break
            stopped=quiet(rates)
            if stop is not None and stopped and stable is None:stable=t
            ahead=q[:2]+.22*np.array([cos(h),sin(h)])
            proof=bool(coupled.clear(scene,list(q[:2]),list(ahead),.60))
            require(proof,'start path obstructed')
            if age is None:
                decision=dict(admit=True,person=False,block=False,invalid=False,proof=proof,source='warm')
            else:
                decision=gate.tick(t0+age*MS,proof and case!='norange')
            # 20 ms takeover for every delivery, loss and braking tick. Same dispatch protocol.
            if age is not None or t%200==0:
                d=decision
                reply=graph.tick(t,stopped,person=d['person'],occupied=d['block'],healthy=not d['invalid'],
                            visible=bool(d['admit'] or d['person'] or d['block']),connected=watch.check(t,t),
                            clearance_confirmed=d['admit'] and d['proof'])
                events.append(dict(t=t,age=age,stopped=stopped,observation=d,reply=reply))
            if age is not None and not reply['permit'] and stop is None:stop=t
            desired=first_move(w,scene,goal,h,reply['permit'])
            cmd+=np.clip(np.asarray(desired)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            target,hit=integrate(w,cmd)
            require(hit is None and q[2]>.25 and 2*(q[4]**2+q[5]**2)<1-cos(pi/4),'contact or tilt')
            plants.append(state());requests.append(desired);commands.append(cmd.copy());mit.append(target)
            rates.append((hypot(*v[:2]),abs(v[5])))
    require(trigger is not None and stop is not None and trigger<=stop,'no moving interlock')
    start,j=trigger//20,stop//20
    after=[r for r in events if r['t']>=stop]
    replay=[r for r in events if r['age'] is not None]
    def first(predicate):
        return next((e['age'] for e in replay if predicate(e['observation'])),None)
    x=np.asarray(plants)
    def peak(i):
        return float(np.max(np.linalg.norm(x[i:,:2]-x[i-1,:2],axis=1)))
    nz=np.flatnonzero(np.any(np.array(commands)[j:]!=0,axis=1))
    tail=int((nz[-1]+1)*20) if len(nz) else 0
    violations=sum(r['reply']['permit'] and not r['observation']['admit'] for r in replay)
    permitted=[r['observation'] for r in replay if r['reply']['permit'] and r['observation']['source']=='replay']
    stale=sum(d['age_ns']+STEP>TTL for d in permitted)
    reused=sum(not d['full'] for d in permitted)
    stop_delay=None if stable is None else stable-stop
    released=sum(e['reply']['permit'] for e in after)
    resumed=sum(bool(np.any(v)) for v in requests[j:])
    ok=bool(stop_delay is not None and stop_delay<=2200 and quiet(rates)
       and all(e['stopped'] for e in after if e['t']>=stable)
       and not (released or resumed or violations) and not np.any(commands[-25:])
       and all('STOP' in e['reply']['effects'] for e in after))
    row=dict(id=scene['id'],case=case,method=method,tag='fused2',batch=CASES[case],
       clock_ns=t0,trigger_ms=trigger,initial_mps=rates[80+start-1][0],decision_ms=stop-trigger,
       trigger_mps=rates[80+j-1][0],reason=after[0]['reply']['reason'],
       issues=','.join(after[0]['observation']['issues']),tail_ms=tail,quiet_ms=stop_delay,
       total_ms=None if stable is None else stable-trigger,peak_m=peak(j),from_stamp_m=peak(start),
       early_ms=first(lambda x:x['alerts']),full_ms=first(lambda x:x['full']),
       first_people_ms=first(lambda x:x['first_people']),fault_ms=first(lambda x:x['telemetry']),
       after_release=released,after_request=resumed,graph_conflicts=violations,full_grants=len(permitted),
       reused_grants=reused,budget_overlap=stale,braked=ok)
    with (folder/(tag+'.npz')).open('xb') as fp:
        np.savez_compressed(fp,plant=x,request=requests,command=commands,mit=mit,
              warm=rates[:80],initial=warm,axis=w.actor.driver.walk.names)
    lines(folder/(tag+'.jsonl'),events)
    return row


def run(lab,folder,n=5):
    from patrol30.dispatch import _AGENT
    vision=folder.parent
    schedules,faults,meta=sources(lab,vision)
    lock=ROOT/'unit_tests/task_p30w_s2r_rgb/main/frozen42.sha256'
    code={}
    for line in lock.read_text().splitlines():
        s,name=line.split(maxsplit=1)
        require(sha(Path(name))==s,'frozen code changed')
        code[str(Path(name).relative_to(ROOT))]=s
    for x in [*Path(__file__).parent.glob('rgb*.py'),lock,
                 *(Path(sys.modules[k].__file__) for k in ('s2r_rgb.feed','s2r_rgb.inputs','s2r_rgb.physical',
                    's2r_cycle.outage','s2r_cycle.dispatch_watch','s2r_recheck.rgb_clocks','s2r.native'))]:
        code[str(x.relative_to(ROOT))]=sha(x)
    folder.mkdir()
    traces=folder/'traces'
    traces.mkdir()
    scenes=extra()
    jobs=[(traces,s,m,c,schedules['fused2'][k:k+36],faults) for s in scenes for c,k in CASES.items() for m in METHODS]
    write(folder/'plan.json',dict(**meta,code=code,agent={p.name:sha(p) for p in
         [_AGENT/(k+'.py') for k in ('engine','interlocks','router','protocol')]},
         python=sys.version,numpy=np.__version__,mujoco=mujoco.__version__,layouts=scenes,
         period_ms=20,methods=METHODS,windows=CASES,replay_ms=DURATION,masked={'loss':[0]},
         jobs=len(jobs),physical_run='fused2'))
    for tag,rows in schedules.items():lines(folder/(tag+'.jsonl'),rows)
    csv_write(folder/'faults.csv',faults)
    with ProcessPoolExecutor(max_workers=n) as pool:
        records=[]
        for row in pool.map(trial,jobs):
            print(row['id'],row['case'],row['method'],row['decision_ms'],row['quiet_ms'],row['braked'],flush=True)
            records.append(row)
    csv_write(folder/'summary.csv',records)
    write(folder/'results.json',records)
    print('total',len(records),'braked',sum(r['braked'] for r in records))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
