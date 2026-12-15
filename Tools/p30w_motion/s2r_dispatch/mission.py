"""Offline autonomous P30W. One process owns one graph, sensor clock and MuJoCo world."""
import sys,json,time
from collections import deque
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from s2r_jointloop import mission as sim,ramp
from s2r_initial.sites_run import offline
from s2r_initial.panel import Guard
from s2r_settle.gate_sweep import MAPS
from . import proof

HERE=Path(__file__).resolve()
TEST=HERE.parents[3]/'unit_tests/task_p30w_s2r_dispatch/mission'
MODES=('hybrid','gpt')
DYNAMICS=('sr9','fit1')
FAULTS=('range','depth','gpt','pair_loss','stale','alarm','common')
verify=sim.require


def simulate(job):
    out,site,layout,dynamics,mode,case=job
    folder=out/(site+'_'+dynamics+'_'+mode+'_'+case)
    folder.mkdir()
    seed=int(site[1:])
    ctx=SimpleNamespace(case=case,panel=Guard.start(folder/'panel.jsonl'))
    draw,interpret=sim.gc.panel,sim.gc.classify
    terrain='flat'
    condition=case if case in ('depth','common','gpt','pair_loss') else 'clean'
    name=f'{site}_{dynamics}_{terrain}_{condition}'
    policy='alarm' if case=='alarm' else 'normal'
    scene=dict(layout,id=site,name=layout['label'])
    start=time.monotonic()

    class Rig(sim.Sensors):
        def __init__(self,*args):
            super().__init__(*args)
            ctx.camera=self
            self.extra=proof.Range()
            self.positions=deque(maxlen=26)

        def update(self,t,w,m,goal,trigger):
            self.now=t
            value=super().update(t,w,m,goal,trigger)
            self.observed=self.history[t][1]
            self.positions.append((t,self.observed))
            if t<0 and t>=-120:
                self.extra.read(t,bool(sim.corridor(self.probe_scene,self.observed[:2],goal)))
            if value:
                self.gz=float(value[1])
                self.visual=value[2]
            return value

    class Watch(sim.Safety):
        def __init__(self):
            super().__init__()
            ctx.monitor=self
            self.previous_window=False

        def observe(self,*args):
            super().observe(*args)
            ok=self.stop
            self.stop=bool(ok and self.previous_window)
            self.previous_window=ok

        def sample(self,t,visual,clear,beat):
            c=ctx.camera
            on=not (case=='range' and 600<=t<1200)
            c.clear=c.extra.read(t,clear,on)
            if c.extra.stamp is None or t-c.extra.stamp>100:self.trip('range_deadline')
            return super().sample(t,visual,c.clear,beat)

    class Dispatch(proof.Graph):
        def __init__(self,job_id,db,counts):
            super().__init__(site,layout,mode,'coupled-'+case+'-'+dynamics,ctx)
            verify(db==':memory:' and len(self.steps)==sum(counts)+3,'graph')
            ctx.graph=self

    def inspect(im):
        tag=interpret(im)
        g=ctx.graph
        ctx.panel.observe(ctx.camera.now,g._index,g._active,tag)
        if ctx.panel.reason:ctx.monitor.trip(ctx.panel.reason)
        return tag

    # Predefined normal and alarm test fixtures. Do not pass fixture labels to dispatch.
    def fixture(old,seed):
        return draw(policy,seed)

    save=sim.write
    def emit(path,obj):
        if path.name=='review.json':
            for row in obj['checks']:
                row['baseline_light']=row['expected']
                row['expected']=policy
        save(path,obj)

    with ExitStack() as stack:
        for module,key,change in [(sim,'write',emit),(sim,'Sensors',Rig),(sim,'Safety',Watch),(sim.gc,'Dispatch',Dispatch),
                    (sim.gc,'panel',fixture),(sim.gc,'classify',inspect),(ramp.hold_plant,'Hold',ramp.Ramp)]:
            stack.enter_context(patch.object(module,key,change))
        result=sim.trial((folder,scene,terrain,dynamics,condition,900000))
    base=folder/name
    with (folder/'ranges.npz').open('xb') as f:
        np.savez_compressed(f,samples=np.array(ctx.camera.extra.records,dtype='i8'))
    review=json.loads((base/'review.json').read_text())
    summary=dict(**result,site=site,graph=ctx.graph.g.key,model=dynamics,mode=mode,case=case,
          fixture=policy,attempts=ctx.attempts,n=len(review['tasks']),acks=sum(r['accepted'] for r in review['replies']),
          recoveries=len(review['restarts']),end=review['reason'],fault=ctx.monitor.fault,
          outcome=review['events'][-1]['status'],ms=review['events'][-1]['ms'],map_sha=layout['hash'],
          route_sha=ctx.graph.digest,folder=folder.name,ranges=sim.sha(folder/'ranges.npz'),
          panel=sim.sha(folder/'panel.jsonl'),lights=[sim.sha(p) for p in sorted(base.glob('station*.png'))])
    sim.write(folder/'case.json',summary)
    print(folder.name,summary['outcome'],summary['end'],summary['acks'],summary['recoveries'],
          round(time.monotonic()-start,2),flush=True)
    return summary


def main(maps,out,group,workers,*ids):
    offline()
    verify(sim.sha(maps)==MAPS,'maps')
    data=json.loads(maps.read_text())
    sites=ids or sorted(data)
    if group=='normal':
        jobs=[(out,s,data[s],model,mode,'normal') for s in sites for model in DYNAMICS for mode in MODES]
    elif group=='paired':
        jobs=[(out,s,data[s],DYNAMICS[i%2],mode,'normal') for i,s in enumerate(sites) for mode in MODES]
    elif group=='fault':
        jobs=[(out,s,data[s],model,mode,case) for s in sites for model in DYNAMICS for mode in MODES for case in FAULTS]
    elif group=='pilot':
        jobs=[(out,s,data[s],'sr9','hybrid',case) for s in sites for case in ('normal','alarm','range','gpt','stale')]
    else:raise ValueError('bad group')
    out.mkdir()
    files=[HERE,HERE.with_name('proof.py'),TEST/'plan.md',Path(sim.__file__),Path(proof.dc.dispatch.__file__),
           Path(proof.dc.__file__),Path(sys.modules['engine'].__file__),Path(sys.modules['interlocks'].__file__)]
    sim.write(out/'design.json',dict(inputs=[(s,m,v,c) for _,s,_,m,v,c in jobs],maps=MAPS,
        source={p.as_posix():sim.sha(p) for p in files},group=group))
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        res=list(pool.map(simulate,jobs))
    sim.write(out/'results.json',res)


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
