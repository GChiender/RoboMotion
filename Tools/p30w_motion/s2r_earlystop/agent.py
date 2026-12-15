"""Request one named local mission. Every observation, acknowledgement and outcome must replay."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json,sys
from . import grade
from .grade import HERE,load,sha,require

def select(jobs,site,batch):
    found=[i for i,j in enumerate(jobs) if j[:2]==[batch,site]]
    if len(found)!=1:raise ValueError('unknown or ambiguous mission')
    return found[0]

def validate(group,note):
    files={group+'.csv'}|{'新图':{'布局.csv'},'面板':{'签收.csv'}}.get(group,set())
    if (group not in grade.GROUPS or note['device'] is not False or note['group']!=group
        or set(note['files'])!=files or note['missions']!=grade.GROUPS[group]):
        raise ValueError('unexpected evidence')
    for f,h in note['files'].items():require(sha(HERE/'核验'/f)==h,'metrics changed')
    require(sha(HERE/group/'设计.json')==note['design'] and sha(HERE/group/'回执.json')==note['receipt'],'inputs')

def read(group):
    if group not in grade.GROUPS:raise ValueError('unknown group')
    validate(group,load(HERE/'核验'/(group+'.json')))
    return grade.read(HERE/'核验'/(group+'.csv'))

def stringify(row):
    return {k:'' if v is None else str(v) for k,v in row.items()}

def detail(r):
    return dict(site=r['site'],case=r['kind'],batch=r['batch'],provider=r['provider'],proposal='scripted',
        model='SR9',reason=r['reason'],outcome=r['outcome'],screen=int(r['passed']),steps=int(r['steps']),
        acknowledged=int(r['signed']),trace=r['trace'],device=False,authorized=False,deployment='REVIEW',
        **{k:float(r[k]) if r[k] else None for k in ('body_fixed_ms','upstream_fixed_ms','wide_ms','near_ms',
          'graph_span_ms','local_span_ms','alert_span_ms','graph8','alert8','end_ms')})

def single(group,site,batch):
    rows=read(group)
    spec=grade.plan(group)
    require(spec==load(HERE/group/'设计.json'),'changed inputs')
    i=select(spec['jobs'],site,batch)
    with TemporaryDirectory(prefix='offline-earlystop-') as path:
        root=Path(path)/group
        sim={'净空':grade.credit,'新图':grade.newworld,'面板':grade.fixtures}.get(group,grade.trial)
        sim.invoke(root,1,dict(spec,jobs=[spec['jobs'][i]]))
        rec,=load(root/'回执.json')
        require(rec==load(HERE/group/'回执.json')[i],'changed trajectory')
        r,photos=grade.score((root,spec['cases'][batch],rec))
        require(stringify(r)==rows[i],'metrics')
        if group=='面板':
            actual=[p for p in grade.read(HERE/'核验/签收.csv') if p['site']==site and p['batch']==batch]
            require(actual and actual==list(map(stringify,photos)),'photos')
        return dict(**detail(rows[i]),reproduced=True,group=group,receipts=photos)

def inspect(group,site):
    runs=[detail(r) for r in read(group) if r['site']==site]
    require(runs,'missing site')
    return dict(group=group,missions=runs,device=False,authorized=False,deployment='REVIEW')

if __name__=='__main__':
    action={'inspect':inspect,'run':single}[sys.argv[1]]
    print(json.dumps(action(*sys.argv[2:]),ensure_ascii=False))
