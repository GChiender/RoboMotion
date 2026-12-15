"""Dispatch only frozen offline scenarios and verify trajectory, pixels and decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys
from . import grade,formal
from .grade import HERE,sha,load,require,csvio

def select(jobs,site,side,batch):
    matches=[i for i,j in enumerate(jobs) if j[:3]==[batch,site,'avoid_'+side]]
    if len(matches)!=1:raise ValueError('unknown or ambiguous mission')
    return matches[0]

def read(group):
    if group not in ('三维','留出','短段','突现'):raise ValueError('group')
    file=HERE/'核验'/(grade.TABLE[group]+'.csv')
    note=load(file.with_suffix('.json'))
    require(not note['device'] and note['group']==grade.NAMES[group] and sha(file)==note['report']
            and sha(HERE/group/'回执.json')==note['receipt'] and sha(HERE/group/'设计.json')==note['design'],'integrity')
    return csvio.read(file)

def detail(r):
    times={k:None if r[k]=='' else float(r[k]) for k in ('entry_ms','body_fixed_ms','upstream_fixed_ms',
        'body_overlap_ms','wide_ms','near_ms','veto_ms','end_ms','strict500')}
    return dict(**times,site=r['site'],case=r['kind'],batch=r['batch'],provider=r['provider'],proposal='scripted',
        model='SR9',reason=r['reason'],outcome=r['outcome'],screen=int(r['passed']),steps=int(r['steps']),
        acknowledged=int(r['signed']),trace=r['trace'],device=False,authorized=False,deployment='REVIEW')

def single(site,side,batch='forecast900',group='三维'):
    rows=read(group)
    spec=grade.design(grade.NAMES[group])
    require(spec==load(HERE/group/'设计.json'),'changed inputs')
    i=select(spec['jobs'],site,side,batch)
    j=spec['jobs'][i]
    with TemporaryDirectory(prefix='offline-reentry-') as path:
        root=Path(path)/group
        formal.invoke(root,1,dict(spec,jobs=[j]))
        rec,=load(root/'回执.json')
        require(rec==load(HERE/group/'回执.json')[i],'changed trajectory')
        r=grade.images(root,spec['cases'][batch],rec)
        require({k:'' if v is None else str(v) for k,v in r.items()}==rows[i],'metrics')
        return dict(**detail(rows[i]),reproduced=True,group=group)

def inspect(site,group='三维'):
    runs=[detail(r) for r in read(group) if r['site']==site]
    require(runs,'missing site')
    return dict(group=group,missions=runs,device=False,authorized=False,deployment='REVIEW')

if __name__=='__main__':
    try:
        action={'inspect':inspect,'run':single}[sys.argv[1]]
        print(json.dumps(action(*sys.argv[2:]),ensure_ascii=False))
    except Exception as e:
        print(json.dumps(dict(error=type(e).__name__,device=False,authorized=False,deployment='REVIEW')))
        raise SystemExit(3) from e
