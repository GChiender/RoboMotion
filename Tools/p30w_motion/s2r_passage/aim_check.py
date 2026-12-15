"""Pair each approach with the frozen original, checking both the commands and the scores."""
import sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_refuge import audit
from .aim_run import BASE,HERE,DEV,MODES,sha,load,read,write,require,cases,activate,configure
from . import aim,aim_run


def one(args):
    root,stage,cfg,model,task,rec=args
    site,mode,case=task
    key=[site,case,'lookout']
    base=root/mode
    with activate(cfg,site,mode):
        groups=audit.one(('new',base,cfg,model,key,rec))
    row,=groups[0]
    source=root/row['source']
    old=next((BASE/'巡检'/case/'lookout').rglob(site+'_sr9_flat_clean/trace.npz'))
    doc=load(source.with_name('review.json'))
    ref=load(old.with_name('review.json'))
    require(doc['tasks']==ref['tasks'] and row['trace']==sha(source),'route')
    with np.load(source) as z, np.load(old) as v:
        require(np.array_equal(z['warm'],v['warm']),'startup')
        n=min(len(z['requested']),len(v['requested']))
        changes=np.flatnonzero(np.any(z['requested'][:n]!=v['requested'][:n],axis=1))
        i=int(changes[0]) if len(changes) else None
        if i is None:require(sha(source)==sha(old),'matched prefix')
        else:
            require(mode!='base','baseline changed')
            for name in ('plant','mit','requested','command','observations','torques'):
                require(np.array_equal(z[name][:i],v[name][:i]),'prefix '+name)
            require(np.array_equal(z['observations'][i],v['observations'][i]),'state')
        require(np.all(z['requested'][z['observations'][:,17]==0]==0),'nonpermitted command')
    def margins(d):
        return min(5.-x['result']['error_deg']-x['result']['yaw_pad_deg'] for x in d['geometry'])
    row.update(mode=mode,stage=stage,old_trace=sha(old),old_reason=ref['reason'],old_margin=margins(ref),
               margin=margins(doc),first_change_ms=i*20 if i is not None else None,
               old_end_ms=ref['events'][-1]['ms'],old_steps=len(ref['replies']))
    for group in groups[1:]:
        for item in group:item.update(mode=mode,stage=stage)
    return groups[:3]


def rank(data):
    choices={}
    for i,mode in enumerate(MODES):
        x=[r for r in data if r['mode']==mode]
        require(len(x)==2 and {v['site'] for v in x}==set(DEV),'missing')
        choices[mode]=[sum(int(r['usable']) for r in x),sum(int(r['steps']) for r in x if not int(r['usable'])),
                        min(float(r['margin']) for r in x),-sum(int(r['end_ms']) for r in x),-i]
    return dict(ranking=choices,choice=max(choices,key=choices.get))


def review(root,stage,out):
    cfg,model=configure()
    choice=load(root/'选择.json')['choice'] if stage=='test' else None
    meta=load(root/(stage+'-inputs.json'))
    files=[Path(aim_run.__file__),Path(aim.__file__),HERE/'plan.md',BASE/'巡检/设计.json',BASE/'核验/任务.csv']
    require(meta==dict(tasks=cases(stage,choice),device=False,input={p.name:sha(p) for p in files}),'inputs')
    todo=[(root,stage,cfg,model,k,r) for k,r in zip(meta['tasks'],load(root/(stage+'-outputs.json')),strict=True)]
    with ProcessPoolExecutor(6) as pool:groups=list(pool.map(one,todo))
    merged=[[x for z in part for x in z] for part in zip(*groups,strict=True)]
    out.mkdir(exist_ok=True)
    for suffix,rows in zip(['任务','签收','照片'],merged):
        audit.save(out,stage+suffix,rows)
    if stage=='dev':
        sel=rank(merged[0])
        write(out/'选择.json',sel)
        print(sel)
    for r in merged[0]:print(r['site'],r['mode'],r['kind'],r['strict'],r['usable'],r['first_change_ms'],r['reason'],r['margin'])

if __name__=='__main__':review(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
