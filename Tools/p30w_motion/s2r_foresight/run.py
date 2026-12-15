"""Paired offline physical trials. Bind geometry, events, plan and classifier before integration."""
from pathlib import Path
import sys
from contextlib import contextmanager
from unittest.mock import patch
from s2r_unseen import rating
from s2r_unseen.run import base
from .rooms import HERE,origin,load,sha,require,write,versions
from .challenge import FULL
MAIN=HERE/'原路'
ALT=HERE/'预判'
EVENTS=HERE/'后向时刻.json'
GROUPS=base.GROUPS
FROZEN='9c56139d182a7a08beae53b2f870b95f48838db62e4fd34661f39764ebb8243f'

def bank():
    require(sha(FULL)==FROZEN,'unsealed rooms')
    b=load(FULL)
    require(versions()==b['versions'] and b['challenge']==sha(FULL_SRC)
        and b['extra']==sha(HERE/'加测计划.md') and b['device'] is False,'source changed')
    return b
FULL_SRC=Path(__file__).with_name('challenge.py')

def plan(g,change):
    b=bank()
    with patch.multiple(origin,BANK=FULL,FROZEN=FROZEN,EVENTS=EVENTS,MAIN=MAIN,rooms=lambda:b):
        spec=origin.plan(g)
    spec['preflight']=dict(version=sha(Path(__file__)),alternate=change)
    if change:
        accepted={s:v['closure'] for s,v in b['proposals'].items() if v['action']=='EAST'}
        spec['jobs']=[j for j in spec['jobs'] if j[1] in accepted]
        d=spec['cases'][GROUPS[g]]
        cfg=d['cfg']
        cfg['closures'].update(accepted)
        cfg['jobs']=[j for j in cfg['jobs'] if j[0] in accepted]
        d['tasks']=cfg['jobs']
    require(len(spec['jobs'])==(6 if change else 40),'scope')
    return spec

def schedule(blank):
    data=origin.events(bank(),blank)
    if not EVENTS.exists():write(EVENTS,data)
    require(load(EVENTS)==data,'changed schedule')
    print('MATCH events',len(data['events']),sha(EVENTS))

def invoke(root,n,change,sites=()):
    spec=plan(root.name,change)
    if sites:
        spec['jobs']=[j for j in spec['jobs'] if j[1] in sites]
        require(len(spec['jobs'])==len(sites),'bad subset')
    with patch.multiple(origin,BANK=FULL,EVENTS=EVENTS),origin.scene(root.name),patch.object(base.upstream,'source',origin.checked):
        origin.lit.invoke(root,n,spec)
    require(spec['preflight']['version']==sha(Path(__file__)) and sha(FULL)==FROZEN,'drift')

def assess(root,out,n,change):
    spec=plan(root.name,change)
    with patch.multiple(origin,EVENTS=EVENTS,plan=lambda g:spec if g==root.name else None):
        rating.evaluate(root,out,n)

if __name__=='__main__':
    mode=sys.argv[1];src=Path(sys.argv[2])
    if mode=='schedule':schedule(src)
    elif mode=='run':invoke(src,int(sys.argv[3]),src.parent.name=='预判')
    elif mode=='check':assess(src,Path(sys.argv[4]),int(sys.argv[3]),src.parent.name=='预判')
    else:raise ValueError('mode')
