"""Delayed real camera observations in MuJoCo. Fixed video replay, virtual range and pose."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from math import dist,hypot,cos,pi
import numpy as np
from .inputs import MS,require,sha,jsonl,write
from .feed import Buffer,dispatch
from s2r_cycle.rooms import integrate,body,coupled,scenes,extra
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_cycle.outage import quiet

CASES=('old_dual','current_dual','current_range','person_fast','person_poll','camera_gap')


def window(root,case):
    name='current' if case.startswith('current') else 'old'
    folder=root/('时序_'+name)
    stamps=folder/'timeline.jsonl'
    require(sha(stamps)==json.loads((folder/'timing.json').read_text())['timeline_sha256'],'timing source')
    rows=jsonl(stamps)
    if name=='current':
        return rows[:56]
    clip=[r for r in rows if (v:=r['views'].get('video2')) and v['segment']==220 and 365<=v['idx']<=480]
    require(len(clip)==116 and len({r['window'] for r in clip})==1,'window changed')
    if case=='camera_gap':
        clip=[r for r in clip if not 424<=r['views']['video2']['idx']<=430]
    return clip


def first_move(w,s,goal,h,enable):
    q=w.data.qpos
    if coupled.deviated(s['start'],goal,q) or coupled.clearance(s,q[:2])<.67:raise ValueError('route')
    return coupled.approach(q,goal,h,enable)


def trial(job):
    scene,case,clip,folder=job
    sid=scene['id']
    full=case.endswith('dual') or case=='current_range'
    period=200 if case=='person_poll' else 20
    buffer=Buffer(clip,'dual' if full else 'person_only')
    counts,tasks=coupled.plan(scene)
    _,goal,h,inspect=tasks[0]
    require(not inspect,'unexpected inspection')
    w,_=body.install(scene)
    w.actor=body.PatrolModes(w)
    q,v=w.data.qpos,w.data.qvel
    sent=np.zeros(3)
    rates=[]
    for _ in range(80):
        _,hit=integrate(w,sent)
        require(not hit,'initial collision')
        rates.append((hypot(*v[:2]),abs(v[5])))
    stop=stable=first_stale=None
    watch=GPTWatch()
    states=[];targets=[];sent_cmd=[];mit=[];events=[]
    calls=0
    stem=sid+'_'+case
    duration=4400 if full else 11200
    with closing(coupled.Dispatch(stem,':memory:',counts)) as graph:
        permit=False
        for ms in range(0,duration,20):
            if ms%period==0:
                event=buffer.consume(ms)
                if event['invalid'] and first_stale is None:first_stale=ms
                # Synthetic geometric clearance only in the isolated human-interrupt experiment.
                # After the first interlock there is no operator restart confirmation.
                next_point=q[:2]+.22*np.array([cos(h),np.sin(h)])
                proof=(not case.endswith('dual') and stop is None and coupled.clear(scene,list(q[:2]),list(next_point),.60))
                need=ms%200==0 or (event['reason']!='no_alarm' and stop is None)
                if need:
                    connected=watch.check(ms,ms)
                    reply=dispatch(graph,ms,quiet(rates),event,proof=bool(proof),connected=connected)
                    calls+=1
                    permit=reply['permit']
                    if (case.endswith('dual') or event['reason']!='no_alarm') and stop is None:stop=ms
                    if stop is not None and quiet(rates) and stable is None:stable=ms
                    events.append(dict(ms=ms,decision=reply['status'],effects=reply['effects'],
                        graph_reason=reply['reason'],permit=permit,stopped=quiet(rates),
                        range_confirmed=bool(proof),**event))
            desired=first_move(w,scene,goal,h,permit)
            sent+=np.clip(np.array(desired)-sent,[-.02,-.02,-.04],[.02,.02,.04])
            act,hit=integrate(w,sent)
            require(not hit and q[2]>.25 and 2*(q[4]**2+q[5]**2)<1-cos(pi/4),'contact or tilt')
            rates.append((hypot(*v[:2]),abs(v[5])))
            states.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            targets.append(desired);sent_cmd.append(sent.copy());mit.append(act)
    require(stop is not None,'interlock never exercised')
    m=stop//20
    x=np.array(states)
    obs=next(r for r in events if r['ms']==stop)
    def distance(i):
        return float(np.linalg.norm(x[i:,:2]-(x[i-1,:2] if i else scene['start']),axis=1).max())
    ok=bool(stable is not None and stable-stop<=2200 and quiet(rates)
         and not np.any(np.array(targets)[m:]) and all(not e['permit'] and 'STOP' in e['effects']
                 for e in events if e['ms']>=stop) and not np.any(sent_cmd[-25:]))
    if full:
        ok=ok and not np.any(targets) and stable==stop
    else:
        ok=ok and rates[80+m-1][0]>.10 and obs['reason']==('invalid' if case=='camera_gap' else 'uncertain')
    row=dict(id=sid,case=case,trigger_ms=stop,trigger_reason=obs['reason'],first_batch=obs['batch'],
             trigger_speed_mps=float(rates[80+m-1][0]),peak_displacement_m=distance(m),
             confirmed_ms=stable,stop_delay_ms=stable-stop if stable is not None else None,
             brake_passed=bool(ok),requests_nonzero=int(np.any(targets,axis=1).sum()),calls=calls,
             first_stale_ms=first_stale)
    if case in ('person_fast','person_poll'):
        first=next(r for r in clip if r['uncertain']+r['near'])
        stamp=first['views']['video2']['estimate_ns']
        t0=clip[0]['ready_ns']
        index=(stamp-t0)//(20*MS)
        require(0<index<m,'pre-trigger')
        row.update(first_alert_idx=first['views']['video2']['idx'],output_to_stop_request_ms=(stop*MS+t0-first['ready_ns'])/MS,
           estimated_frame_to_request_ms=(stop*MS+t0-stamp)/MS,
           peak_from_frame_m=distance(index))
    write(folder/(stem+'.json'),dict(result=row,events=events))
    with (folder/(stem+'.npz')).open('xb') as f:
        np.savez_compressed(f,plant=x,request=targets,command=sent_cmd,mit=mit,axis=w.actor.driver.walk.names,
                            warm=rates[:80])
    return row


def run(root,folder,only=()):
    layouts=[s for s in scenes()+extra() if not only or s['id'] in only]
    require(len(layouts)==(len(only) if only else 36),'wrong scenes')
    clips={k:window(root,k) for k in CASES}
    folder.mkdir(parents=True)
    sources=[Path(__file__),Path(__file__).with_name('inputs.py'),Path(__file__).with_name('feed.py'),
             Path(coupled.__file__),Path(body.__file__),Path(sys.modules[integrate.__module__].__file__),
             *(root/('时序_'+name)/'timeline.jsonl' for name in ('old','current'))]
    write(folder/'plan.json',dict(cases=CASES,age_budget_ms=250,max_stop_ms=2200,
        replay='exogenous fixed recording',inputs={str(i.relative_to(i.parent.parent)):sha(i) for i in sources},
        windows={k:[v['batch'] for v in clip] for k,clip in clips.items()}))
    jobs=[(s,k,clips[k],folder) for s in layouts for k in CASES]
    with ProcessPoolExecutor(max_workers=min(12,len(jobs))) as pool:
        rows=list(pool.map(trial,jobs))
    write(folder/'results.json',rows)
    for k in CASES:
        section=[v for v in rows if v['case']==k]
        print(k,len(section),sum(r['brake_passed'] for r in section),
             {key:(min(r[key] for r in section),max(r[key] for r in section))
                for key in ('trigger_ms','trigger_speed_mps','peak_displacement_m','stop_delay_ms')})
    print('misses',[(r['id'],r['case']) for r in rows if not r['brake_passed']])


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
