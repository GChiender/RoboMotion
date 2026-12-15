"""Simulation-only assembly. The caller may choose a frozen trial, never a live destination."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_earlystop import credit,trial,fixtures,coast,newworld,inspection,relay
from s2r_earlystop.trial import run,require,sha
from s2r_earlystop.fixtures import sim
from .context import HERE,load
from . import steer

PARENT=trial.HERE
DEV=('原控','纠偏','联合')
execute=run.one

def pins():
    paths=[HERE/'plan.md',Path(__file__)]+[Path(m.__file__) for m in
        (steer,coast,credit,inspection,inspection.panel,relay,fixtures,newworld,sim,sim.gc.variant,credit.recheck)]
    return {p.name:sha(p) for p in paths}

def development(group):
    require(group in DEV,'roster')
    template=load(PARENT/'净空/设计.json')
    recipes={};jobs=[];cases={};old={}
    for src in ['短段','净空']:
        p=PARENT/src
        conf=load(p/'设计.json')
        meta=load(PARENT/'核验'/(src+'.json'))
        require(meta['design']==sha(p/'设计.json') and meta['receipt']==sha(p/'回执.json'),'source')
        old[src]=meta
        for job in conf['jobs']:
            key,s=job[:2]
            if src=='短段' and (s!='V904' or key=='early_forecast'):continue
            if src=='净空' and group!='联合' and key!='once_late_forecast':continue
            batch=('guard_' if group=='联合' else '')+key
            jobs.append([batch,*job[1:]])
            cases[batch]=conf['cases'][key]
            recipes[batch]=dict(parent=src,key=key,fixture='normal' if group=='联合' else None)
    require(len(jobs)==(22 if group=='联合' else 6),'design')
    return dict(group=group,device=False,inputs=template['inputs'],formal=template['formal'],jobs=jobs,cases=cases,
             programs=recipes,prior=old,code=pins())

def program(site,batch):
    require(batch.startswith('guard_'),'fixture')
    kind=batch.split('_')[-1] if batch.startswith('guard_test_') else 'normal'
    idx,label,variant=fixtures.SCENES[kind]
    return [dict(n=i,expected=label if i==idx else 'normal',variant=variant if i==idx else 'clean',
               seed=9620000+int(site[1:])*100+i) for i in (1,2,3)]

def setup_hooks(stack,legs,edits,adjust,merge):
    if adjust:
        current=sim.gc.variant.adjust
        def revised(mode,q,goal,h,start,cmd):
            u=current(mode,q,goal,h,start,cmd)
            v=steer.correct(q,goal,h,start,u) if mode=='center' and cmd[0]>0 else u
            edits.append([*q[:2],*goal,h,*start,*u,*v])
            return v
        stack.enter_context(patch.object(sim.gc.variant,'adjust',revised))
    if merge:
        initial=sim.setup
        def setup(*args,**kw):
            w,p=initial(*args,**kw)
            coast.attach(w,'split',legs)
            return w,p
        stack.enter_context(patch.object(sim,'setup',setup))
        stack.enter_context(patch.object(fixtures,'source',program))

def one(args):
    root,_,_,j=args
    key,s,k=j[:3];merge=key.startswith('guard_')
    name=key[6:] if merge else key
    short=name in ('late_forecast','clear_forecast')
    edits=[];legs=[]
    with ExitStack() as stack:
        if not short:
            stack.enter_context(newworld.scene(name))
            stack.enter_context(patch.object(credit.recheck,'observe',credit.extra_observation))
        stack.enter_context(patch.object(run,'Bus',relay.Relay if short else credit.Extra))
        setup_hooks(stack,legs,edits,root.name!='原控',merge)
        item=(fixtures.one if merge else execute)(args)
    base=root/key/'medium'/k/'lookout'
    if merge:
        require(len(legs)>160,'brake')
        p=base/(s+'-raw.npz')
        leg,gz,n=map(np.asarray,zip(*legs))
        with p.open('xb') as stream:np.savez_compressed(stream,leg=leg,gz=gz,n=n)
        item['raw']=sha(p)
    if root.name!='原控':
        p=base/(s+'-correction.npz')
        with p.open('xb') as stream:np.savez_compressed(stream,updates=np.asarray(edits).reshape(-1,13))
        item['updates']=sha(p)
    return item

def invoke(root,n,spec):
    require(spec['group']==root.name and spec['code']==pins() and not spec['device'],'version')
    with patch.object(run,'one',one):trial.formal.invoke(root,n,spec)
    require(spec['code']==pins(),'code changed')

if __name__=='__main__':
    root=Path(sys.argv[1])
    invoke(root,int(sys.argv[2]),development(root.name))
