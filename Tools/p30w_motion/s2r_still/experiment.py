"""Offline intervention below the frozen patrol graph. No access to map IDs in the controller."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_lighting import path,run as previous
from s2r_lighting.run import ex,upstream,GROUPS,require,sha
from .context import load,HERE
from .hold import Rear

OLD=previous.HERE/'改线'
ORIGINAL=upstream.source
ATTACH=ex.coast.attach
MODES=('base','pose','brake','combined')

def pins(mode):
    require(mode in MODES,'unknown treatment')
    paths=[Path(__file__),Path(__file__).with_name('hold.py'),HERE/'plan.md',previous.HERE.parent/'SHA256SUMS']
    if mode in ('pose','combined'):paths.append(Path(__file__).with_name('pose.py'))
    if mode in ('brake','combined'):paths.append(Path(__file__).with_name('brake.py'))
    return {p.name:sha(p) for p in paths}

def plan(group,mode):
    require(group in GROUPS,'unknown job')
    spec=path.plan(group)
    require(spec==load(OLD/group/'设计.json') and spec['device'] is False,'reference')
    return dict(spec,standstill=dict(profile=mode,versions=pins(mode),
                reference=sha(OLD/group/'回执.json')))

def run_case(args,mode):
    root,_,_,job=args
    state=Rear()
    has_pose=mode in ('pose','combined')
    has_brake=mode in ('brake','combined')
    if has_pose:from . import pose
    if has_brake:from . import brake
    class Stream(ex.sim.Sensors):
        def update(self,t,w,m,*args,**kw):
            v=super().update(t,w,m,*args,**kw)
            if t>=0:
                state.monitor=m
                state.rear=v[2]['pair'][1]
            return v
    stages=[]
    def setup(w,method,legs):
        (pose.attach if has_pose else ATTACH)(w,method,legs)
        core=w.actor.step
        filt=brake.Filter() if has_brake else None
        def actor(omega,down,q,v,cmd):
            m=getattr(state,'monitor',None)
            active=False if m is None else state.update(m.blocked,state.rear,m.fault,m.connected)
            early=core(omega,down,q,v,cmd)
            if has_pose and m is not None and (m.fault or not m.connected):
                early=early.copy()
                early[:12,0]=legs[-1][0]
            changed=early if filt is None else filt.step(active,cmd,early)
            stages.append((active,early[:12,0].copy(),changed[:12,0].copy()))
            return changed
        w.actor.step=actor
    with patch.object(ex.sim,'Sensors',Stream),patch.object(ex.coast,'attach',setup):
        rec=ORIGINAL(args)
    key,site,k=job[:3]
    out=root/key/'medium'/k/'lookout'/(site+'-stand.npz')
    gate,leg,target=map(np.asarray,zip(*stages))
    require(len(gate)>160 and not gate[:160].any(),'bad warm-up')
    with out.open('xb') as f:np.savez_compressed(f,gate=gate,leg=leg,target=target)
    rec['stand']=sha(out)
    return rec

def invoke(root,n,spec):
    mode=spec['standstill']['profile']
    base=plan(root.name,mode)
    sites={j[1] for j in spec['jobs']}
    require(1<=len(sites)<=32 and spec==dict(base,jobs=[j for j in base['jobs'] if j[1] in sites]),'changed condition')
    with patch.object(upstream,'source',partial(run_case,mode=mode)):
        path.invoke(root,n,spec)
    require(base==plan(root.name,mode),'version changed')

if __name__=='__main__':
    root=Path(sys.argv[1])
    spec=plan(root.name,sys.argv[3])
    if len(sys.argv)>4:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sys.argv[4:]]
        require(len(spec['jobs'])==len(sys.argv[4:]),'site selection')
    invoke(root,int(sys.argv[2]),spec)
