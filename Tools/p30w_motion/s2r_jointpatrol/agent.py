"""Request one named local mission. Every observation, acknowledgement and outcome must replay."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json,sys
from . import audit,experiment,develop,final,nose
from .experiment import HERE,load,sha,require
from s2r_earlystop import grade
STAGES=dict(原控=6,纠偏=6,微调=6,转向=6,联合=22,**final.GROUPS)
SIGNED={'面板','联合','新图','旧图'}

def accepted(r):
    return (all(int(r[k])==v for k,v in [('complete',1),('alarm_signed',0),('panels',3),('passed',1),('graph8',1),('alert8',1)])
            and (not int(r['entered']) or r['strict500']=='1'))


def select(jobs,site,batch):
    found=[i for i,j in enumerate(jobs) if j[:2]==[batch,site]]
    if len(found)!=1:raise ValueError('unknown or ambiguous mission')
    return found[0]

def validate(group,note):
    files={group+'.csv'}
    if group in SIGNED:files.add(group+'签收.csv')
    if group=='新图':files.add('布局.csv')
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
        model='SR9',reason=r['reason'],outcome=r['outcome'],screen=int(r['passed']),steps=int(r['steps']),
        acknowledged=int(r['signed']),alarm_signed=int(r['alarm_signed']),
        checked_panels=int(r['panels']),patrol_ok=accepted(r),full_rgb_archive=bool(int(r['rgb_complete'])),trace=r['trace'],scene_rgb=False,device=False,authorized=False,deployment='REVIEW',
        **{k:float(r[k]) if r[k] else None for k in ('body_fixed_ms','upstream_fixed_ms','wide_ms','near_ms',
          'graph_span_ms','local_span_ms','alert_span_ms','graph8','alert8','end_ms')})

def single(group,site,batch):
    rows=read(group)
    spec=audit.spec_for(group)
    require(spec==load(HERE/group/'设计.json'),'changed inputs')
    i=select(spec['jobs'],site,batch)
    with TemporaryDirectory(prefix='offline-jointpatrol-') as path:
        root=Path(path)/group
        sim=final if group in final.GROUPS else develop if group in nose.RATES else experiment
        sim.invoke(root,1,dict(spec,jobs=[spec['jobs'][i]]))
        rec,=load(root/'回执.json')
        require(rec==load(HERE/group/'回执.json')[i],'changed trajectory')
        r,photos=audit.score((root,spec,rec))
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
    tasks=read('新图')
    worlds=grade.read(HERE/'核验/布局.csv')
    require(len(worlds)==32 and {r['site'] for r in worlds}=={r['site'] for r in tasks},'map set')
    jobs=[]
    for w in worlds:
        episodes=[r for r in tasks if r['site']==w['site']]
        c,u,v=[next(r for r in episodes if r['batch']=='guard_'+k+'_forecast') for k in ('empty_clear','once_late','return_late')]
        require(len(episodes)==3,'triplet')
        jobs.append(dict(site=w['site'],label=w['label'],empty=accepted(c),single=accepted(u),
                return_review=v['outcome']=='REVIEW' and v['reason']=='hold_timeout',seen=[r['reason'] for r in (c,u,v)]))
    return dict(jobs=jobs,device=False,authorized=False,proposal='scripted',deployment='REVIEW')

if __name__=='__main__':
    action={'fleet':fleet,'inspect':inspect,'run':single}[sys.argv[1]]
    print(json.dumps(action(*sys.argv[2:]),ensure_ascii=False))
