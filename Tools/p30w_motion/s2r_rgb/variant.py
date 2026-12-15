"""Isolated route variants in simulation. Source of position is perfect simulated pose."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math,sys
from .inputs import write,require,sha
from . import circuit
from s2r_cycle.rooms import coupled,body

MODES=('center','slow')


def adjust(mode,q,goal,h,start,cmd):
    require(mode in MODES,'unknown intervention')
    u=list(cmd)
    if mode=='center' and not u[0] and not u[1] and abs(u[2])>.4:
        dx,dy=start[0]-q[0],start[1]-q[1]
        err=math.hypot(dx,dy)
        if err>.06:
            yaw=body.heading(q)
            k=min(2*(err-.06),.080)/err
            u[0]=k*(dx*math.cos(yaw)+dy*math.sin(yaw))
            u[1]=k*(dy*math.cos(yaw)-dx*math.sin(yaw))
            u[2]*=1.-.25*min(1.,(err-.06)/.04)
    if mode=='slow' and u[0]>0:
        dx,dy=goal[0]-q[0],goal[1]-q[1]
        dist=dx*math.cos(h)+dy*math.sin(h)
        if dist<.20:
            u[0]=min(u[0],.1+.05*max(0.,(dist-.03)/.17))
    return u


def once(job):
    s,mu,stage,mode=job
    tasks=coupled.plan(s)[1]
    start={}
    for i,(_,goal,h,inspect) in enumerate(tasks):
        if not inspect:
            key=tuple(goal),h
            require(key not in start,'ambiguous target')
            start[key]=tasks[i-1][1] if i else s['start']
    base=coupled.approach
    hits=0
    def test(q,goal,h,permit):
        nonlocal hits
        u=base(q,goal,h,permit)
        if not permit or not any(u):return u
        a=adjust(mode,q,goal,h,start[(tuple(goal),h)],u)
        hits+=int(u!=a)
        return a
    with patch.object(coupled,'approach',test):
        r=circuit.once((s,mu,stage,None))
    return dict(**r,mode=mode,adjusted_ticks=hits)


def run(base,stage):
    stage.mkdir()
    frozen=base/'验收证据/frozen.sha256'
    for entry in frozen.read_text().splitlines():
        digest,name=entry.split(maxsplit=1)
        require(sha(Path(name))==digest,'baseline change')
    todo=[]
    for mode in MODES:
        folder=stage/mode
        folder.mkdir()
        for mu in circuit.terrain.LEVELS:(folder/f'mu_{round(mu*100):03d}').mkdir()
        write(folder/'plan.json',dict(mode=mode,jobs=[(s['id'],mu) for s,mu in circuit.jobs()],
            inputs={p.name:sha(p) for p in [frozen,Path(circuit.__file__),Path(__file__),
                Path(circuit.terrain.__file__),Path(circuit.rooms.__file__)]}))
        todo.extend((s,mu,folder,mode) for s,mu in circuit.jobs())
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows=list(pool.map(once,todo))
    for mode in MODES:
        group=[r for r in rows if r['mode']==mode]
        write(stage/mode/'summary.json',group)
        print(mode,sum(int(r['validated']) for r in group),len(group))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
