"""Sealed paired interventions at identical world entry times. No robot imports."""
import sys
from pathlib import Path
from functools import partial
from unittest.mock import patch
from s2r_jointloop import sight
from s2r_refuge import study as parent
from s2r_refuge.study import runs,previous,planner,require,sha,load,write
from . import field,occlude

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_passage/main'
OLD=parent.OLD.parent/'通道避让01'
TYPES=(('slow',.8),('fast',1.25))


def scenarios(branch):
    yield 'clear','clear',0.,False
    for name,v in TYPES:
        for side in ('plus','minus'):
            yield side+name,side,v,False
            if branch=='direct':yield side+name+'W',side,v,True
    if branch=='avoid':
        for key in planner.EXTRA:yield key,key,0.,False


def design():
    cfg,model=parent.design()
    require(sha(OLD/'SHA256SUMS')=='da32d6b6eadf47af67c9be3770d106b8ef89a9b4c68d0457250fa75e7024b65e'
        and cfg==load(OLD/'巡检/设计.json'),'prior release')
    conditions={}
    todo=[];denied=[]
    for site in planner.SITES:
        for branch in ('direct','avoid'):
            for case,key,speed,wide in scenarios(branch):
                name=branch+'_'+case
                if branch=='avoid' and not cfg['closures'][site]['legs']:
                    denied.append(dict(site=site,kind=name,reason='no_route'))
                    continue
                prior=cfg['conditions'][branch+'_'+key][site]
                c=dict(prior,speed=speed,wide=wide,slot=key,reference=prior['start']+prior['at'],
                    start=prior['start']-field.LEAD.get(speed,0))
                require(c['start']+c['at']>3000 and c['start']+c['at']+field.DURATION.get(speed,3980)<14000,'horizon')
                conditions.setdefault(name,{})[site]=c
                todo.append([site,name,'lookout'])
    require(len(todo)==400 and len(denied)==112,'scope')
    frozen={p.name:sha(p) for p in (Path(__file__),Path(field.__file__),Path(occlude.__file__),HERE/'plan.md',OLD/'SHA256SUMS')}
    return dict(cfg,conditions=conditions,layout='passage',jobs=todo,rejected=denied,passage=frozen),model


def job(args):
    dest,model,cfg,s,name,a=args
    walls=cfg['maps'][s]['boxes']
    wide=cfg['conditions'][name][s]['wide']
    with patch.object(runs.world,'cross',field.cross),patch.object(runs.sector,'visible',partial(field.free,walls,wide)),push_image(walls):
        return previous.job(args)


def push_image(walls):
    return patch.object(sight,'image',partial(occlude.image,walls))


def launch(dest,n,spec):
    cfg,model=design()
    print('planned',len(cfg['jobs']),'skipped',len(cfg['rejected']),flush=True)
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(dest,n,[[*spec,'lookout']] if spec else None)


if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])
