"""Frozen offline trial. The world schedule is separate from the controller."""
from s2r_blind import extension
import math,sys
from pathlib import Path
from unittest.mock import patch
from s2r_passage import study as base
from s2r_passage.study import runs,require,sha,load,write,field
from s2r_vantage.field import flank
from . import layout
from .layout import HERE,HOME,X,SITES
OLD=base.OLD.parent/'全长横穿01'
ORIGINAL=runs.entry.limit


def capped(mode,q,start,cmd):
    if tuple(start)!=tuple(HOME):return cmd
    local=(1.2+(q[0]-HOME[0]),4.+(q[1]-HOME[1]))
    return ORIGINAL(mode,local,(1.2,4.),cmd)


def setup(s,legs,name,key,speed):
    slot=int(s['id'][1:])-601
    # Default start and side for the sudden unmarked encounters, before any motion.
    c=base.planner.world(base.planner.SITES[slot],key)
    c.update(speed=speed,wide=False,slot=key,anchor=[*HOME,0.],distance=X-HOME[0])
    if speed:c.update(start=4600-c['at'])
    if key in ('left','right'):c=flank(s,legs[0],c,c['side'])
    c['reference']=c['start']+c['at']+field.LEAD.get(speed,0)
    require(c['reference']>=3000 and c['reference']+4000<=14000,'clock')
    return c


def design(wide):
    data,model=base.design()
    require(sha(OLD/'SHA256SUMS')=='8f7bd33743383321c2994c77d67c4d8f5cfbb48083ea26c80caa0bed7b95f584' and
        data==load(OLD/'实验/设计.json'),'prior')
    scenes=layout.maps()
    maps={k:v[0] for k,v in scenes.items()}
    require(maps==load(HERE/'地图/地图.json'),'maps')
    todo=[];conditions={};plans={}
    for site,(scene,_,paths) in scenes.items():
        legs=paths[int(wide)]
        plans[site]=dict(legs=legs,status='SIMULATE',cells=[layout.area(False)],reservation=layout.area(wide))
        for key,slot,speed,_ in base.scenarios('avoid'):
            if not wide and key!='clear':continue
            name='avoid_'+key
            conditions.setdefault(name,{})[site]=setup(scene,legs,name,slot,speed)
            todo.append([site,name,'lookout'])
    frozen={p.name:sha(p) for p in (Path(__file__),Path(layout.__file__),Path(base.__file__),HERE/'plan.md',
             HERE/'地图/地图.json',OLD/'SHA256SUMS',Path(runs.entry.__file__))}
    require(len(todo)==(224 if wide else 32),'jobs')
    return dict(data,layout='buffer' if wide else 'standard',sweep=frozen,home=HOME,maps=maps,
        closures=plans,conditions=conditions,jobs=todo,rejected=[]),model


def translated(cmd,pose,start,home):
    require(list(home)==HOME,"wrong origin")
    return capped("slow",pose,start,cmd)

def job(args):
    with patch.object(extension,"moved",translated):
        return base.job(args)


def launch(dest,n,wide):
    cfg,model=design(wide)
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',job):
        runs.launch(dest,n)


if __name__=='__main__':
    require(sys.argv[3] in ('standard','buffer'),'arm')
    launch(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='buffer')
