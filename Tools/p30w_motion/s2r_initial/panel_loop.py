"""Non-networked full dynamics with a latched review on first non-normal panel."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import json,sys
from unittest.mock import patch
from s2r_jointloop import mission as sim
from .panel import Guard

# Original lights are unchanged. Station numbers are one-based.
COVERS={'P43':2,'P44':1,'P45':2,'P46':3}


class Session:
    """Per-job bridge. Only classifier output reaches Guard. The renderer has no gate reference."""
    def __init__(self,guard,classifier):
        self.guard=guard
        self.classifier=classifier
        self.dispatch=None
        self.monitor=None
        self.now=None

    def inspect(self,image):
        try:label=self.classifier(image)
        except Exception:label='unknown'
        d=self.dispatch
        if (d is None or self.monitor is None or d.steps[d._index]['skill']!='inspect'):
            self.guard.reject('panel_no_context',self.now,None,None)
        else:
            self.guard.observe(self.now,d._index,d._active,label)
        if self.guard.reason and self.monitor is not None:self.monitor.trip(self.guard.reason)
        return label if type(label) is str and label in ('normal','alarm') else 'unknown'

    def feedback(self,d,t,kw):
        if kw.get('done') and d.steps[d._index]['skill']=='inspect':
            self.guard.consume(t,d._index,d._active)
        if self.guard.reason:
            if self.monitor is not None:self.monitor.trip(self.guard.reason)
            kw.update(healthy=False,clearance_confirmed=False,done=False)


def run_one(job):
    out,scene,model,condition=job
    base=out/condition
    name=scene['id']+'_'+model+'_flat_clean'
    ledger=base/(name+'.jsonl')
    session=Session(Guard.start(ledger),sim.gc.classify)
    original=sim.gc.panel
    count=0

    def draw(status,seed):
        nonlocal count
        count+=1
        cover=condition=='covered' and count==COVERS[scene['id']]
        return original(status,seed,cover=cover)

    class Dispatch(sim.gc.Dispatch):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            session.dispatch=self
        def tick(self,t,stopped,**kw):
            session.feedback(self,t,kw)
            r=super().tick(t,stopped,**kw)
            if session.guard.reason:
                sim.require(not r['permit'] and not r['complete'] and r['status']=='REVIEW',
                            'review lost at dispatcher')
            return r

    class Adapter(sim.Adapter):
        def before(self,t,monitor):
            session.now,session.monitor=t,monitor
            if session.guard.reason:monitor.trip(session.guard.reason)
            return super().before(t,monitor)

    with ExitStack() as s:
        s.enter_context(patch.object(sim.gc,'panel',draw))
        s.enter_context(patch.object(sim.gc,'classify',session.inspect))
        s.enter_context(patch.object(sim.gc,'Dispatch',Dispatch))
        s.enter_context(patch.object(sim,'Adapter',Adapter))
        result=sim.trial((base,scene,'flat',model,'clean',900000))
    return dict(**result,group=condition,journal=sim.sha(ledger),why=session.guard.reason)


def run(out,workers):
    sim.require(1<=workers<=6,'worker limit')
    out.mkdir()
    jobs=[]
    for condition in ('natural','covered'):
        (out/condition).mkdir()
        for scene in sim.layouts():
            if condition=='covered' and scene['id'] not in COVERS:continue
            for model in ('sr9','fit1'):
                jobs.append((out,scene,model,condition))
    root=Path(__file__).resolve().parents[3]
    files=[Path(__file__),Path(__file__).with_name('panel.py'),Path(sim.__file__),
           root/'unit_tests/task_p30w_s2r_initial/panel/plan.md']
    sim.write(out/'design.json',dict(jobs=[(s['id'],m,k) for _,s,m,k in jobs],covers=COVERS,
              source={str(f.relative_to(root)):sim.sha(f) for f in files}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(run_one,jobs))
    sim.write(out/'results.json',results)
    print('finished',len(results))


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
