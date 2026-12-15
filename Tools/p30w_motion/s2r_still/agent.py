"""Local proposal and dispatch for the pinned, matched P30W trials."""
from tempfile import TemporaryDirectory
from pathlib import Path
import sys,json
from s2r_lighting import agent as baseline
from s2r_lighting.agent import accepted,select,stringify,original
from s2r_frontier.bundle import safe_copy
from . import experiment,rating
from .experiment import OLD,load,sha,require,GROUPS
from .context import HERE
BASE=HERE/'姿态'
STAGES={m+g:32 for m in ('改线','驻停') for g in GROUPS}

def read(label):
    if label not in STAGES:raise ValueError('not a supported simulation')
    if label.startswith('改线'):return baseline.read(label)
    g=label[2:]
    d=BASE/'核验'
    info=load(d/(g+'.json'))
    need={g+'.csv',g+'签收.csv'}
    got=set(info['files'])
    require(got==need or got==need|{g+'无效.csv'},'tables')
    require(info['group']==g and info['device'] is False and info['missions']==32 and
            sha(BASE/g/'设计.json')==info['design'] and sha(BASE/g/'回执.json')==info['receipt'],'review')
    for name,h in info['files'].items():require(sha(d/name)==h,'changed table')
    source=baseline.read('改线'+g)
    rows=rating.read(d/(g+'.csv'))
    for r,b in zip(rows,source,strict=True):
        require(r['site']==b['site'] and r['batch']==b['batch'] and r['reference']==b['trace'] and r['device']=='0','pairing')
    return rows

def detail(r):
    return dict(**original(r),base_trace=r['reference'],first_adjustment_ms=int(r['first_change_ms']) if r['first_change_ms'] else None,
                pose_ticks=int(r['hip_ticks']),rear_ticks=int(r['filter_ticks']),previous_pass=int(r['old_pass']))

def inspect(label,site):
    if label.startswith('改线'):return baseline.inspect(label,site)
    r,=[t for t in read(label) if t['site']==site]
    return dict(group=label,missions=[detail(r)],device=False,authorized=False,deployment='REVIEW')

def single(label,site):
    rows=read(label)
    if label.startswith('改线'):return baseline.single(label,site)
    g=label[2:]
    settings=experiment.plan(g,rating.profile(g))
    require(settings==load(BASE/g/'设计.json'),'pinned setup')
    i=select(settings['jobs'],site,GROUPS[g])
    require(rows[i]['site']==site,'order')
    with TemporaryDirectory(prefix='still-') as scratch:
        root=Path(scratch)/g
        if g=='后向':
            ref,=[t for t in read('驻停空场') if t['site']==site]
            p=BASE/ref['source']
            require(p.resolve()==p and p.is_relative_to(BASE/'空场') and sha(p)==ref['trace'],'empty reference')
            safe_copy(p,root.parent/p.relative_to(BASE))
        experiment.invoke(root,1,dict(settings,jobs=[settings['jobs'][i]]))
        receipt,=load(root/'回执.json')
        require(receipt==load(BASE/g/'回执.json')[i],'trajectory')
        r,photos,invalid=rating.review((root,settings,receipt,baseline.read('改线'+g)[i]))
        require(stringify(r)==rows[i],'scores')
        for name,values in [('签收',photos),('无效',invalid)]:
            f=BASE/'核验'/(g+name+'.csv')
            previous=[q for q in rating.read(f) if q['site']==site] if f.exists() else []
            require(previous==list(map(stringify,values)),name)
        return dict(**detail(rows[i]),reproduced=True,group=label,receipts=photos)

def fleet():
    catalog={k:{v['site']:v for v in read(k)} for k in STAGES}
    jobs=[]
    for site in sorted(catalog['驻停空场']):
        pairs=[]
        for g in GROUPS:
            old,new=[catalog[m+g][site] for m in ('改线','驻停')]
            pairs.append(dict(scenario=g,previous=accepted(old),passed=accepted(new),reason=new['reason'],
                       complete=int(new['complete']),trace=new['trace'],prior=old['trace']))
        jobs.append(dict(site=site,variants=pairs,ok=all(r['passed'] for r in pairs),prior_ok=all(r['previous'] for r in pairs)))
    require(len(jobs)==32,'count')
    return dict(jobs=jobs,device=False,authorized=False,proposal='scripted',deployment='REVIEW')

if __name__=='__main__':
    print(json.dumps({'run':single,'inspect':inspect,'fleet':fleet}[sys.argv[1]](*sys.argv[2:]),ensure_ascii=False))
