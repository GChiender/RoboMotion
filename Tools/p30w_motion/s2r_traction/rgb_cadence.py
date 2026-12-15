"""Legacy physical.trial cadence: Buffer every 20 ms, graph every 200 ms or on first veto."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from math import hypot,cos,sin,pi
import sys
import numpy as np
from s2r_cycle.rooms import extra,body,coupled,integrate
from s2r_cycle.outage import quiet
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_rgb.inputs import jsonl,require,write,lines,sha
from s2r_rgb.feed import Buffer,dispatch
from s2r_rgb.physical import first_move
from .rgb_gate import legacy,STEP
from .rgb_source import TAGS


def trial(job):
    folder,tag=job
    scene=extra()[0]
    rows=jsonl(folder.parent/(tag+'.jsonl'))
    first=rows[0]['ready_ns']
    n=(rows[-1]['ready_ns']-first+STEP-1)//STEP+1
    gate=Buffer(list(map(legacy,rows)),'dual')
    counts,tasks=coupled.plan(scene)
    _,goal,h,_=tasks[0]
    name=scene['id']+'-cadence-'+tag
    w,_=body.install(scene)
    w.actor=body.PatrolModes(w)
    v,q=w.data.qvel,w.data.qpos
    rates=[];cmd=np.zeros(3)
    for _ in range(80):
        _,hit=integrate(w,cmd)
        require(hit is None,'initial contact')
        rates.append((hypot(*v[:2]),abs(v[5])))
    stop=None
    watch=GPTWatch()
    events=[];states=[];req=[];sent=[];mit=[]
    with closing(coupled.Dispatch(name,':memory:',counts)) as graph:
        for i in range(n):
            t=i*20
            obs=gate.consume(t)
            if t%200==0 or (obs['reason']!='no_alarm' and stop is None):
                proof=bool(stop is None and coupled.clear(scene,list(q[:2]),
                         list(q[:2]+.22*np.array([cos(h),sin(h)])),.60))
                reply=dispatch(graph,t,quiet(rates),obs,proof=proof,connected=watch.check(t,t))
                events.append(dict(t=t,observation=obs,reply=reply,proof=proof))
                if obs['reason']!='no_alarm' and stop is None:stop=t
            target=first_move(w,scene,goal,h,reply['permit'])
            cmd+=np.clip(np.asarray(target)-cmd,[-.02,-.02,-.04],[.02,.02,.04])
            action,hit=integrate(w,cmd)
            require(hit is None and q[2]>.25 and 2*(q[4]**2+q[5]**2)<1-cos(pi/4),'contact or tilt')
            rates.append((hypot(*v[:2]),abs(v[5])))
            states.append(np.r_[q[:7],v[:6],q[w.qi],v[w.vi]])
            req.append(target);sent.append(cmd.copy());mit.append(action)
    arrays=dict(plant=states,request=req,command=sent,mit=mit,axis=w.actor.driver.walk.names,warm=rates[:80])
    with (folder/(name+'.npz')).open('xb') as fp:np.savez_compressed(fp,**arrays)
    lines(folder/(name+'.jsonl'),events)
    with np.load(folder.parent/'cold'/('P31-strict-'+tag+'.npz')) as ref:
        same=all(np.array_equal(ref[k],v) for k,v in arrays.items())
    return dict(tag=tag,steps=n,received=gate.n,graph_calls=len(events),first_veto=stop,
           permits=sum(int(e['reply']['permit']) for e in events),same_as_strict=bool(same),
           nonzero=int(np.any(sent,axis=1).sum()),quiet=quiet(rates))


def run(folder):
    out=folder/'cadence'
    out.mkdir()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(trial,[(out,tag) for tag in TAGS]))
    write(folder/'cadence.json',dict(sha256=sha(Path(__file__)),results=rows))
    print(rows)


if __name__=='__main__':run(Path(sys.argv[1]))
