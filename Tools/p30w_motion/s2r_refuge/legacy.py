"""Revisit the 14 prior sudden entries on the original maps, keeping the old no-go strip."""
import sys,math
from pathlib import Path
from unittest.mock import patch
from .study import load,sha,require,old,previous,planner,runs,write,HERE,OLD
from patrol30 import route

KEYS=('avoid_clearW0','avoid_plusW0','avoid_minusW0')


def design():
    cfg,model=old.design()
    require(cfg==load(OLD/'巡检/设计.json'),'baseline')
    todo=[]
    refused=[]
    for site,item in sorted(cfg['closures'].items()):
        if item['legs']:
            src=cfg['conditions'][KEYS[1]][site]
            x,y,h=src['anchor']
            d=src['distance']
            for i in range(-9,10):
                u=x+d*math.cos(h)-.08*i*math.sin(h)
                v=y+d*math.sin(h)+.08*i*math.cos(h)
                item['cells'].append([u-.05,v-.05,u+.05,v+.05,1.])
            sc=cfg['maps'][site]
            try:
                leg=route.itinerary(dict(sc,boxes=sc['boxes']+item['cells']))
                require(sum(map(len,leg))+3<=48,'count')
                item['legs']=leg
            except ValueError as exc:
                if str(exc)!='no route':raise
                item.update(legs=None,status='REVIEW',reason='two_strips')
        for k in KEYS:
            (todo if item['legs'] else refused).append([site,k,'lookout'])
    return dict(cfg,schedule=[],jobs=todo,rejected=refused,revision=sha(Path(__file__)),
                hypothesis=sha(HERE/'补充计划.md')),model


def launch(root):
    cfg,model=design()
    print('legacy',cfg['jobs'],len(cfg['rejected']),flush=True)
    with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',old.job):
        runs.launch(root,4)


if __name__=='__main__':launch(Path(sys.argv[1]))
