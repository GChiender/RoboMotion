"""Offline one-shot dispatcher. Only a named, frozen simulation can be requested."""
from tempfile import TemporaryDirectory
from pathlib import Path
import sys,json
from s2r_scenecam.agent import accepted,select,stringify,detail as original
from s2r_earlystop import grade
from s2r_frontier.bundle import safe_copy
from . import path,run,rating
from .run import HERE,GROUPS,PRIOR,load,sha,require

MODES={'原路':(HERE,run),'改线':(HERE/'改线',path)}
STAGES={a+g:32 for a in MODES for g in GROUPS}

def spec(label):
    if label not in STAGES:raise ValueError('unrecognized simulation')
    return (*MODES[label[:2]],label[2:])

def read(label):
    base,engine,g=spec(label)
    output=base/'核验'
    proof=load(output/(g+'.json'))
    required={g+'.csv',g+'签收.csv'}
    actual=set(proof['files'])
    require(actual==required or actual==required|{g+'无效.csv'},'unrecognized result')
    require(proof['changed'] is (engine==path) and proof['device'] is False and proof['group']==g and
            proof['missions']==STAGES[label] and proof['receipt']==sha(base/g/'回执.json') and
            proof['design']==sha(base/g/'设计.json'),'mission metadata')
    for name,digest in proof['files'].items():
        require(sha(output/name)==digest,'table changed')
    rows=grade.read(output/(g+'.csv'))
    require(len(rows)==len({r['site'] for r in rows})==32,'sites')
    return rows

def detail(row):
    return dict(**original(row),rerouted=bool(int(row['changed'])),extra_holds=int(row['extra']),
                extra_wait_ms=int(row['wait_ms']),terminal_invalid=int(row['terminal']))

def inspect(label,site):
    r,=[r for r in read(label) if r['site']==site]
    return dict(group=label,missions=[detail(r)],device=False,authorized=False,deployment='REVIEW')

def single(label,site):
    rows=read(label)
    base,engine,g=spec(label)
    settings=engine.plan(g)
    require(settings==load(base/g/'设计.json'),'frozen plan')
    i=select(settings['jobs'],site,GROUPS[g])
    require(rows[i]['site']==site,'row order')
    with TemporaryDirectory(prefix='lit-offline-') as scratch:
        root=Path(scratch)/g
        if g=='后向':
            reference,=[x for x in read(label[:2]+'空场') if x['site']==site]
            f=base/reference['source']
            require(sha(f)==reference['trace'] and f.is_relative_to(base/'空场'),'pairing')
            safe_copy(f,root.parent/f.relative_to(base))
        engine.invoke(root,1,dict(settings,jobs=[settings['jobs'][i]]))
        receipt,=load(root/'回执.json')
        require(receipt==load(base/g/'回执.json')[i],'trajectory')
        row,votes,bad=rating.score((root,settings,receipt,HERE if engine==path else PRIOR))
        require(stringify(row)==rows[i],'score')
        for key,items in [('签收',votes),('无效',bad)]:
            p=base/'核验'/(g+key+'.csv')
            prior=[r for r in grade.read(p) if r['site']==site] if p.exists() else []
            require(prior==list(map(stringify,items)),key)
        return dict(**detail(rows[i]),reproduced=True,group=label,receipts=votes)

def fleet():
    all_rows={k:{r['site']:r for r in read(k)} for k in STAGES}
    jobs=[]
    for site in sorted(load(PRIOR/'场景.json')['events']):
        for mode in MODES:
            tests={}
            for g in GROUPS:
                r=all_rows[mode+g][site]
                tests[g]=dict(passed=accepted(r),completed=int(r['complete']),unknown=int(r['unknown']),
                        reason=r['reason'],trace=r['trace'],extra=int(r['extra']))
            jobs.append(dict(site=site,mode=mode,variants=tests,ok=all(t['passed'] for t in tests.values())))
    require(len(jobs)==64,'route count')
    return dict(jobs=jobs,device=False,authorized=False,proposal='scripted',deployment='REVIEW')

if __name__=='__main__':
    action={'fleet':fleet,'inspect':inspect,'run':single}[sys.argv[1]]
    print(json.dumps(action(*sys.argv[2:]),ensure_ascii=False))
