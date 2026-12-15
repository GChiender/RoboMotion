"""Matched physical perturbations injected by the simulation, never by the supervisor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
from . import hold_run as sim
from .hold_run import Adapter,Plant,ROOT,gc,require,sha,read,write

PUSH=ROOT/'unit_tests/task_p30w_s2r_traction/hold/push.md'


def clock(t,kind,receipt):
    at=3000 if kind=='clearance' else None if receipt is None else receipt+20
    return at is not None and at<=t<at+100


def worker(job):
    kind,args=job
    receipt=None
    applied=[]
    class Agent(Adapter):
        def after(self,t,r):
            nonlocal receipt
            super().after(t,r)
            if r['status']=='STEP_DONE' and receipt is None:receipt=t

    class Wind(Plant):
        def step(self,w,cmd):
            t=len(self.elapsed)*20-3200
            body=w.model.body('base_link').id
            on=clock(t,kind,receipt)
            w.data.xfrc_applied[body,1]=24. if on else 0.
            if on:applied.append(t)
            return super().step(w,cmd)

    with patch.object(sim,'Plant',Wind),patch.object(sim,'Adapter',Agent):
        entry=sim.simulate(*args)
    require(len(applied)==5 and applied==list(range(applied[0],applied[0]+100,20)),'force schedule')
    return dict(**entry,kind=kind,push_ms=applied,receipt_ms=receipt)


def run(root):
    folder=root/'push'
    folder.mkdir()
    marks=read(root/'plan.json')['marks']
    jobs=[]
    for kind in ('clearance','handoff'):
        for model in ('sr9','fit1'):
            for s in (gc.unseen()[2],gc.unseen()[4]):
                for flag in (False,True):
                    out=folder/(kind+'_'+model+'_'+('hold' if flag else 'once'))
                    out.mkdir(exist_ok=True)
                    jobs.append((kind,(s,'up2',model,12,flag,marks['up2_'+s['id']],'clean',out)))
    write(folder/'plan.json',dict(protocol=sha(PUSH),script=sha(Path(__file__)),source=sha(root/'plan.json'),
          force_N=[0.,24.,0.],duration_ms=100,phase=['clearance','handoff'],trials=len(jobs)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(worker,jobs))
    write(folder/'runs.json',out)


if __name__=='__main__':run(Path(sys.argv[1]))
