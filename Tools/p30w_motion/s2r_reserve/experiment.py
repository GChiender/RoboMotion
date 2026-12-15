"""Paired simulated rollouts with the same sensor deadlines, graph and plant."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_visibility import fixture,run as previous,rooms,edges,receipts
from s2r_rgb.inputs import require,sha,write
from . import policy,shadow,layouts,learn
sim=previous.sim.route.sim
ARMS=('prior','brake','gray')
CAM=previous.sim.CAM
MODEL='6d576949ad9fd5329a3762fcc940bfd4f4337a8657442abb8dcf8a6230d1b55f'
MAP='686c1fab324d3c4be9b5bb8d54dd0ac571c420175e9bae783ba49df383ca857e'
def scene(key):
    i=int(key[1:])-401
    require(key==f'N{401+i}' and 0<=i<24,'scene')
    k='dark' if i<4 else 'gray' if i<10 else 'sudden' if i<18 else 'empty_mask' if i<22 else 'empty'
    level=21+5*(i%4) if k=='dark' or i in (18,19) else (48,57,64,73,82,87)[i%6]
    return dict(kind=k,target=i<18,start=[120,160,200,240,380,400,420,440][i%8],
         side=1 if i%2==0 else -1,distance=1.03+.08*(i%5),width=12+5*(i%5),level=level)

def plan(src):
    require(sha(src/'训练组/模型.json')==MODEL and sha(src/'地图/地图.json')==MAP,'changed inputs')
    prev=previous.rooms.O/'视觉/交付余量01/地图'
    cfg,model=previous.plan(prev)
    maps=receipts.read(src/'地图/地图.json')
    require(len(maps)==24 and not set(maps).intersection(cfg['maps']),'leakage')
    modules=[policy,shadow,layouts,learn,fixture,previous,sim]
    cfg.update(rule=receipts.read(src/'训练组/模型.json')['rule'],new_sources={p.name:sha(p) for p in
      [Path(x.__file__) for x in modules]+[Path(__file__),learn.HERE/'plan.md']},grid=MAP,fitted=MODEL,
      jobs=[[s,a] for s in sorted(maps) for a in ARMS],maps=maps,scenario={s:scene(s) for s in maps})
    return cfg,model

def job(args):
    dest,model,cfg,key,arm=args
    require([key,arm] in cfg['jobs'],'unlisted')
    root=dest/arm
    events=[]
    create=sim.setup
    status=[False,0.,None,np.zeros(3)]
    class Observer(sim.Safety):
        def sample(self,t,*a):
            ok=super().sample(t,*a)
            status[0]=bool(self.blocked and not ok)
            status[2]=t
            return ok
    def instrument(*args):
        w,p=create(*args)
        actor=w.actor.step
        def step(omega,gravity,q,v,cmd):
            raw=actor(omega,gravity,q,v,cmd)
            if status[0] and max(abs(i) for i in cmd)>1e-10:
                x=policy.state(v[-4:],status[3])
                if not events or status[2]-events[-1][0]>20:
                    status[1]=0. if arm=='prior' else policy.decide(cfg['rule'],x)
                modified=policy.brake(raw,v[-4:],cmd,True,status[1])
                events.append([status[2],status[1],*x,*v[-4:],*raw[-4:,1],*modified[-4:,1]])
                raw=modified
            status[3]=cmd.copy()
            return raw
        w.actor.step=step
        return w,p
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(sim,'Safety',Observer))
        ctx.enter_context(patch.object(sim,'setup',instrument))
        ctx.enter_context(patch.object(fixture,'config',scene))
        ctx.enter_context(patch.object(fixture,'quick',shadow.recognize if arm=='gray' else edges.quick))
        # Earlier launcher expects a directory named mask, only its visibility predicate changes.
        result=previous.job((root,model,cfg['model']['margin'],key,'mask'))
    file=root/(key+'-brake.json')
    write(file,events)
    return dict(site=key,arm=arm,brake=sha(file),result=result)
def launch(src,out,n):
    cfg,model=plan(src)
    out.mkdir()
    write(out/'验证前冻结.json',cfg)
    for arm in ARMS:previous.sim.tx.prepare(out/arm/'mask/alert',cfg['maps'])
    with ProcessPoolExecutor(n) as pool:
        results=list(pool.map(job,[(out,model,cfg,*j) for j in cfg['jobs']]))
    write(out/'回执.json',results)
    print(len(results),'complete')
if __name__=='__main__':launch(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
