"""Fresh, paired layouts. The condition has no moving target."""
from pathlib import Path
import sys
from .study import HERE,PLANS,OLD,frozen,load,require,sha,launch
from . import maps

def configure(arm):
    require(arm in ('straight','pulse'),'branch')
    root=HERE/'地图'
    d=load(OLD/'宽带/设计.json')
    scenes=load(root/'地图.json')
    paths=load(root/'路线.json')
    require(list(scenes)==maps.SITES==list(paths),'scope')
    jobs=[];conditions={};closure={}
    for j,(s,m) in enumerate(scenes.items()):
        legs=paths[s]
        require(maps.old.planner.allowed(m,maps.old.area(True),legs),'route')
        closure[s]=dict(legs=legs,status='SIMULATE',cells=[maps.old.area(False)],reservation=maps.old.area(True))
        jobs.append([s,'avoid_clear','lookout'])
        c=d['conditions']['avoid_clear']['S'+str(601+j)]
        require(not c['target'] and c['anchor'][:2]==m['start'],'empty')
        conditions[s]=c
    pins={f.name:sha(f) for f in [*root.glob('*'),Path(maps.__file__),Path(__file__),HERE/'留图.md']}
    return dict(d,maps=scenes,closures=closure,conditions={'avoid_clear':conditions},jobs=jobs,
        keeper=arm,layout='new',coast=frozen(),fresh=pins)

if __name__=='__main__':launch(Path(sys.argv[1]),configure(sys.argv[2]),int(sys.argv[3]))
