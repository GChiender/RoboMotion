"""Factorial check of terminal straight-line length in the original benchmark geometry."""
import math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from . import aim_run as run,aim_route,aim
from .aim_run import require,load,write,sha,previous,ALL,DEV,BASE,activate
from patrol30 import mission,route
from s2r_refuge import audit
import numpy as np

def propose(cfg):
    result={}
    for s in ALL:
        scene=cfg['maps'][s]
        legs=route.itinerary(scene)
        new=[]; reasons=[]
        for n,leg in enumerate(legs):
            target,reason=aim_route.proposal(scene,leg)
            require(len(leg)==len(target) and target[-1]==leg[-1],'target')
            for begin,end in zip(([scene['start'] if not n else legs[n-1][-1]]+target[:-1]),target):
                require(math.dist(begin,end)<=2.600000001 and route.clear(scene,begin,end),'route')
            if reason=='extended':
                require(leg[:-2]==target[:-2] and
                  abs(math.atan2(leg[-1][1]-leg[-2][1],leg[-1][0]-leg[-2][0])-
                      math.atan2(target[-1][1]-target[-2][1],target[-1][0]-target[-2][0]))<1e-8,'tangent')
            new.append(target);reasons.append(reason)
        result[s]=dict(legs=new,reasons=reasons,changed=int(new!=legs),prior=legs)
    return result

def schedule(root,cfg):
    chosen=load(root.parent/'选择.json')['choice']
    require(chosen=='yaw','preregistered control')
    plans=propose(cfg)
    sites=[s for s in ALL if plans[s]['changed']]
    require(len(sites)==6 and set(DEV)<=set(sites),'design')
    tasks=[[s,m,k] for k in ('direct_clear','direct_plus','direct_minus') for s in (sites if k=='direct_clear' else DEV)
                for m in ('base',chosen)]
    src=[Path(x.__file__) for x in (run,aim_route,aim)]+[Path(__file__),run.HERE/'正式/路线补充计划.md',root.parent/'选择.json']
    return dict(maps=plans,tasks=tasks,files={x.name:sha(x) for x in src},device=False)

def context(cfg,site):
    plan=propose_one(cfg['maps'][site])
    def itinerary(s):
        require(s['id']==site and all(s[k]==cfg['maps'][site][k] for k in ('size','boxes','start','points')),'identity')
        return plan
    return patch.object(mission,'itinerary',itinerary)


def propose_one(scene):
    return [aim_route.proposal(scene,k)[0] for k in route.itinerary(scene)]


def worker(task):
    root,cfg,model,s,m,k=task
    with context(cfg,s):return run.execute(task)


def launch(root):
    cfg,model=run.configure()
    spec=schedule(root,cfg)
    root.mkdir()
    write(root/'设计.json',spec)
    for s,m,k in spec['tasks']:
        d=root/m/k/'lookout/mask/alert'
        if not d.exists():previous.ex.e.previous.sim.tx.prepare(d,cfg['maps'])
    with ProcessPoolExecutor(6) as pool:
        jobs={pool.submit(worker,(root,cfg,model,*key)):key for key in spec['tasks']}
        for j in as_completed(jobs):
            try:j.result()
            except Exception as exc:print('FAILED',jobs[j],repr(exc),repr(exc.__cause__),flush=True)
        write(root/'回执.json',[j.result() for j in jobs])


def verify(args):
    root,cfg,model,key,rec=args
    site,mode,case=key
    work=root/mode
    with context(cfg,site),activate(cfg,site,mode):
        groups=audit.one(('new',work,cfg,model,[site,case,'lookout'],rec))
    row,=groups[0]
    source=root/row['source']
    ref=(root.parent/mode if (root.parent/mode/case/'lookout'/(site+'-run.json')).is_file() else BASE/'巡检')
    baseline=next((ref/case/'lookout').rglob(site+'_sr9_flat_clean/trace.npz'))
    spec=cfg['maps'][site]
    doc=load(source.with_name('review.json'))
    old=load(baseline.with_name('review.json'))
    require(sha(source)==row['trace'] and doc['tasks']!=old['tasks'] and len(doc['tasks'])==len(old['tasks']),'route')
    changed=[n for n,(x,y) in enumerate(zip(doc['tasks'],old['tasks'])) if x[1]!=y[1]]
    require(len(changed)==1 and not doc['tasks'][changed[0]][3],'one bend')
    with np.load(source) as z,np.load(baseline) as v:
        n=min(len(z['requested']),len(v['requested']))
        changes=np.flatnonzero(np.any(z['requested'][:n]!=v['requested'][:n],axis=1))
        i=int(changes[0])
        for name in ('plant','mit','requested','command','observations','torques'):
            require(np.array_equal(z[name][:i],v[name][:i]),'prefix '+name)
        require(np.array_equal(z['observations'][i],v['observations'][i]) and z['observations'][i,1]==changed[0],'intervention')
    def margins(d):return min(5.-x['result']['error_deg']-x['result']['yaw_pad_deg'] for x in d['geometry'])
    row.update(mode=mode,stage='extended',old_trace=sha(baseline),old_reason=old['reason'],old_margin=margins(old),
               margin=margins(doc),first_change_ms=i*20,old_end_ms=old['events'][-1]['ms'],old_steps=len(old['replies']))
    for group in groups[1:]:
        for item in group:item.update(mode=mode,stage='extended')
    return groups[:3]


def review(root,out):
    cfg,model=run.configure()
    spec=schedule(root,cfg)
    require(load(root/'设计.json')==spec,'spec')
    tasks=[(root,cfg,model,k,r) for k,r in zip(spec['tasks'],load(root/'回执.json'),strict=True)]
    with ProcessPoolExecutor(6) as pool:groups=list(pool.map(verify,tasks))
    merged=[[x for z in part for x in z] for part in zip(*groups,strict=True)]
    for suffix,rows in zip(['任务','签收','照片'],merged):
        audit.save(out,'extended'+suffix,rows)
    for r in merged[0]:print(r['site'],r['mode'],r['kind'],r['strict'],r['usable'],r['first_change_ms'],r['reason'],r['margin'])

if __name__=='__main__':
    if sys.argv[1]=='launch':launch(Path(sys.argv[2])/'延长')
    elif sys.argv[1]=='review':review(Path(sys.argv[2])/'延长',Path(sys.argv[3]))
    else:raise ValueError('mode')
