"""Frozen offline joint policy. Map creation and configuration precede rollouts."""
from contextlib import ExitStack,nullcontext
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy
from functools import partial
import sys
from . import experiment as ex,layouts,nose,record
from .experiment import run,HERE,PARENT,sha,require,load
from .context import write

GROUPS={'新图':96,'面板':8,'旧图':24}
def choose():
    choices=[]
    for g in nose.RATES:
        root=HERE/g
        source=load(root/'回执.json')
        vals=[]
        for item in source:
            batch,s,k=item['episode'][:3]
            p,=(root/batch/'medium'/k).rglob(s+'_sr9_flat_clean/review.json')
            j=load(p)
            h,=[x['result'] for x in j['geometry'] if x['goal'][:2]==j['tasks'][0][1]]
            vals.append(dict(site=s,batch=batch,upper_mm=(h['error_m']+h['position_pad_m'])*1000,
                             complete=int(j['reason']=='complete'),sha=sha(p)))
        require(len(vals)==6,'calibration')
        choices.append(dict(group=g,rate=nose.RATES[g],failures=sum(1-v['complete'] for v in vals),
                worst=max(v['upper_mm'] for v in vals),examples=vals))
    pick=min(choices,key=lambda c:(c['failures'],c['worst'],c['rate']))
    return dict(device=False,selected=pick['rate'],dev=choices,layout=sha(HERE/'地图.json'),
               plan=sha(HERE/'地图计划.md'),code=ex.pins(),
               extra={p.name:sha(p) for p in (Path(__file__),Path(nose.__file__),Path(layouts.__file__),Path(record.__file__))})

def plan(g):
    p=choose()
    require(load(HERE/'冻结.json')==p and g in GROUPS,'lock')
    jobs=[];cases={};programs={}
    if g=='旧图':
        d=load(PARENT/'短段/设计.json')
        for j in d['jobs']:
            b='guard_'+j[0]
            jobs.append([b,*j[1:]])
            cases[b]=d['cases'][j[0]]
            programs[b]=dict(parent='短段',key=j[0],fixture='normal')
    else:
        bank=load(HERE/'地图.json')
        source=ex.newworld.novel.matrix.cases()[0]['standard']
        for i,row in enumerate(bank['table']):
            s=row['site']
            if g=='面板' and i%4:continue
            types=['return_late_forecast','once_late_forecast','empty_clear_forecast'] if g=='新图' else [
                'test_'+('red1','falsegreen','stuck','replay')[(i//4)%4]]
            for key in types:
                b='guard_'+key
                if b not in cases:
                    d=deepcopy(source);cfg=d['cfg']
                    cfg.update(closures=bank['closures'],maps=bank['maps'],horizon=20000,conditions={},jobs=[])
                    d.update(horizon=20000,tasks=cfg['jobs'])
                    cases[b]=d;programs[b]=dict(parent=None,key=key,fixture=key[5:] if key.startswith('test_') else 'normal')
                d=cases[b];cfg=d['cfg']
                k=row['kind'] if 'late_' in key else 'avoid_clear'
                c=deepcopy(source['cfg']['conditions'][k]['U801'])
                if c['target']:
                    c=layouts.flank(cfg['maps'][s],cfg['closures'][s]['legs'][0],c,c['side'])
                    c.update(start=row['late']-c['at'],reference=row['late'])
                cfg['conditions'].setdefault(k,{})[s]=c
                require(run.geometry(d,s,k)[0]==bool(c['target']),'blocked approach '+s)
                cfg['jobs'].append([s,k,'lookout'])
                jobs.append([b,s,k,'forecast',50,.55,False])
    require(len(jobs)==GROUPS[g],'matrix')
    return dict(device=False,code=ex.pins(),final=p,inputs=run.pins(),formal=ex.trial.formal.sources(),
          group=g,jobs=jobs,cases=cases,programs=programs)

def invoke(root,n,spec):
    with ExitStack() as stack:
        if root.name=='旧图':
            stack.enter_context(patch.object(ex.newworld,'scene',lambda name:nullcontext()))
            stack.enter_context(patch.object(ex.credit,'Extra',ex.relay.Relay))
            stack.enter_context(patch.object(ex.credit,'extra_observation',ex.credit.original))
        stack.enter_context(patch.object(record.world,'packets',record.extended))
        stack.enter_context(patch.object(ex.steer,'correct',partial(nose.assist,spec['final']['selected'])))
        ex.invoke(root,n,spec)
    require(choose()==spec['final'],'postflight')

if __name__=='__main__':
    if sys.argv[1]=='lock':
        file=HERE/'冻结.json'
        if not file.exists():write(file,choose())
        for g in GROUPS:print(g,len(plan(g)['jobs']))
    else:
        root=Path(sys.argv[1])
        invoke(root,int(sys.argv[2]),plan(root.name))
