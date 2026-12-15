"""Request one named local mission. Every observation, acknowledgement and outcome must replay."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json,sys
from . import run,rating
from .run import HERE,load,sha,require
from s2r_earlystop import grade
STAGES={k:32 for k in run.GROUPS}
SIGNED=set(STAGES)

def accepted(r):
    return all(int(r[k])==v for k,v in [('mission_ok',1),('qualified',1),('device',0),('unknown',0)])

def select(jobs,site,batch):
    found=[i for i,j in enumerate(jobs) if j[:2]==[batch,site]]
    if len(found)!=1:raise ValueError('unknown or ambiguous mission')
    return found[0]

def validate(group,note):
    files={group+'.csv'}
    if group in SIGNED:files.add(group+'签收.csv')
    if (group not in STAGES or note['device'] is not False or note['group']!=group
        or set(note['files'])!=files or note['missions']!=STAGES[group]):
        raise ValueError('unexpected evidence')
    for f,h in note['files'].items():require(sha(HERE/'核验'/f)==h,'metrics changed')
    require(sha(HERE/group/'设计.json')==note['design'] and sha(HERE/group/'回执.json')==note['receipt'],'inputs')

def read(group):
    if group not in STAGES:raise ValueError('unknown group')
    validate(group,load(HERE/'核验'/(group+'.json')))
    return grade.read(HERE/'核验'/(group+'.csv'))

def stringify(row):
    return {k:'' if v is None else str(v) for k,v in row.items()}

def detail(r):
    return dict(site=r['site'],case=r['kind'],batch=r['batch'],provider=r['provider'],proposal='scripted',
        model='SR9',reason=r['reason'],outcome=r['outcome'],screen=int(r['qualified']),bad_frames=int(r['unknown']),restarts=int(r['restarts']),steps=int(r['steps']),
        acknowledged=int(r['signed']),alarm_signed=int(r['alarm_signed']),
        checked_panels=int(r['panels']),patrol_ok=accepted(r),full_rgb_archive=bool(int(r['rgb_complete'])),trace=r['trace'],scene_rgb=True,device=False,authorized=False,deployment='REVIEW',
        **{k:float(r[k]) if r.get(k) else None for k in ('quiet_ms','exposure_ms','seen_ms','paired_ms','body_fixed_ms',
          'graph_span_ms','local_span_ms','alert_span_ms','graph8','alert8','end_ms')})

def single(group,site):
    rows=read(group)
    spec=run.plan(group)
    batch=run.GROUPS[group]
    require(spec==load(HERE/group/'设计.json'),'changed inputs')
    i=select(spec['jobs'],site,batch)
    with TemporaryDirectory(prefix='offline-scenecam-') as path:
        root=Path(path)/group
        run.invoke(root,1,dict(spec,jobs=[spec['jobs'][i]]))
        rec,=load(root/'回执.json')
        require(rec==load(HERE/group/'回执.json')[i],'changed trajectory')
        r,photos=rating.score((root,spec,rec))
        require(stringify(r)==rows[i],'metrics')
        if group in SIGNED:
            actual=[p for p in grade.read(HERE/'核验'/(group+'签收.csv')) if p['site']==site and p['batch']==batch]
            require(actual==list(map(stringify,photos)),'photos')
        return dict(**detail(rows[i]),reproduced=True,group=group,receipts=photos)

def inspect(group,site):
    runs=[detail(r) for r in read(group) if r['site']==site]
    require(runs,'missing site')
    return dict(group=group,missions=runs,device=False,authorized=False,deployment='REVIEW')

def fleet():
    rows={g:read(g) for g in STAGES}
    jobs=[]
    for site in sorted(load(HERE/'场景.json')['events']):
        variants={}
        for g,table in rows.items():
            r,=[v for v in table if v['site']==site]
            variants[g]=dict(reason=r['reason'],passed=accepted(r),unknown=int(r['unknown']),trace=r['trace'])
        jobs.append(dict(site=site,variants=variants,ok=all(r['passed'] for r in variants.values())))
    require(len(jobs)==32,'world count')
    return dict(jobs=jobs,device=False,authorized=False,proposal='scripted',deployment='REVIEW')

if __name__=='__main__':
    action={'fleet':fleet,'inspect':inspect,'run':single}[sys.argv[1]]
    print(json.dumps(action(*sys.argv[2:]),ensure_ascii=False))
