"""Read-only synchronized replay of the same 96 synthetic patrols in two versions."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from s2r_crossing import view as prior
from s2r_crossing.context import HERE as OLD
from s2r_crossing.view import require, read, sha, runs, SITES, KINDS

PARENT='7028e81a8d9155177fca49b4d9ae1149f4872822de4a5298153d8bb8ee20c73c'


def intermediate(old,new,start):
    """Allow only a mid-segment checkpoint in the existing plan."""
    restored=deepcopy(new)
    leg=restored['legs'][0]
    require(len(leg)>1,'first segment')
    mid=leg.pop(0)
    require(old==restored and len(mid)==2 and
            np.allclose(mid,(np.asarray(start)+leg[0])/2,atol=1.e-9,rtol=0),'changed route')
    return mid


def observe(events,n):
    t=np.array([e['ms'] for e in events])
    require(len(t) and t[0]==0 and np.all(t%20==0) and np.all(np.diff(t)>0),'observer clock')
    ix=np.searchsorted(t,np.arange(n)*20,side='right')-1
    stages=[e['initial_watch'] for e in events]
    require(all(s in ('initial','observe','released','review') for s in stages),'observer stage')
    ok=np.array([s in ('initial','released') for s in stages])
    permit=np.array([e['permit'] for e in events])
    require(np.array_equal(permit,ok & np.array([e['original'] for e in events])),'observer veto')
    return runs(~ok[ix]),runs(permit[ix])


def receipts(records,jobs):
    require([r['job'] for r in records]==jobs,'receipt order')
    subset=[r for r in records if r['job'][:2]==['standard','medium']]
    out={tuple(r['job'][2:4]):r for r in subset}
    require(len(out)==len(subset),'duplicate receipts')
    return out


def source(root):
    sibling=root.parent.parent/'路口预警01'/'三维'
    old=sibling if sibling.exists() else OLD/'三维'
    design=read(root/'设计.json')
    previous=read(old/'设计.json')
    require(sha(old/'设计.json')==design['parent']==PARENT and
            design['stage']=='matrix' and previous['stage']=='full' and
            design['device'] is previous['device'] is False,'offline comparison')
    require(prior.order(previous['jobs'])==prior.order(design['jobs']),'roster')
    new=design['cases']['standard']
    before=previous['cases']['standard']
    require(dict(new,cfg=dict(new['cfg'],closures=before['cfg']['closures']))==before,
            'timing, map or camera changed')
    return old,previous,design


def record(root,design,site,kind,rec,new):
    folder=root/'standard/medium'/kind/'lookout'
    sample=prior.job(root,design['cases']['standard'],site,kind)
    if rec is not None:
        require(rec['record']==read(folder/(site+'-run.json')) and rec['link']==sample['link'],
                'receipt mismatch')
    p,=folder.rglob(site+'_sr9_flat_clean/review.json')
    j=read(p)
    events=j['events']
    n=sample['end']//20
    if new:
        watch,graph=observe(events,n)
    else:
        require(all('initial_watch' not in e for e in events),'old observer')
        watch,graph=[],runs(prior.upstream(events,n)[1])
    accepted={r['id'] for r in j['replies'] if r['accepted']}
    checked=[[c['station'],c['ms'],c['predicted']==c['expected'] and c['action_id'] in accepted]
             for c in j['checks']]
    require(sum(x[2] for x in checked)==sample['audit']['panels'],'signed panels')
    return dict(sample,checks=checked,watch=watch,graph=graph)


def layout(previous,design,site):
    cfg=design['cases']['standard']['cfg']
    m=cfg['maps'][site]
    route=cfg['closures'][site]
    require(m['size']==[16.4,11.2] and m['id']==site,'layout')
    old=previous['cases']['standard']['cfg']['closures'][site]
    mid=intermediate(old,route,m['start'])
    return dict(name=m['name'],boxes=m['boxes'],points=m['points'],start=m['start'],
                cells=route['cells'],path=[m['start']]+[v for leg in route['legs'] for v in leg],
                checkpoint=mid,cases=[])


def pair(old,previous,root,design,s,k,before=None,after=None):
    a=record(old,previous,s,k,before,False)
    b=record(root,design,s,k,after,True)
    require(all(a[key]==b[key] for key in ('reference','anchor','offset','side','kind')),
            'different crossing')
    def first(v):
        return v['rows'][0][0][0] if v['rows'][0] else None
    require(first(a)==first(b),'different warning clock')
    return dict(b,old=a)


def _site(job):
    s,old,previous,root,design,before,after=job
    result=layout(previous,design,s)
    for k in KINDS:
        result['cases'].append(pair(old,previous,root,design,s,k,before[s,k],after[s,k]))
    return s,result


def collect(root):
    from concurrent.futures import ProcessPoolExecutor
    root=Path(root)
    old,previous,design=source(root)
    before=receipts(read(old/'回执.json'),previous['jobs'])
    after=receipts(read(root/'回执.json'),design['jobs'])
    jobs=[(s,old,previous,root,design,before,after) for s in SITES]
    with ProcessPoolExecutor(4) as pool:
        return dict(pool.map(_site,jobs))


def render(sites):
    payload=json.dumps(sites,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    require(template.count('@@DATA@@')==1,'evidence slot')
    return template.replace('@@DATA@@',payload)


if __name__=='__main__':
    data=collect(sys.argv[1])
    with Path(sys.argv[2]).open('x',encoding='utf-8') as f:f.write(render(data))
