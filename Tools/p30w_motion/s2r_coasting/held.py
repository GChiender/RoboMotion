"""Out-of-development virtual layouts. Keep identical world and hardware assumptions in each pair."""
from pathlib import Path
import sys
from . import trial,batch,world
from .trial import study,HERE,OLD,load,sha,require
from s2r_sweep import layout

def freeze():
    root=HERE/'地图'
    scenes=load(root/'地图.json')
    plans=load(root/'路线.json')
    require(list(scenes)==list(plans)==world.SITES,'map list')
    d=trial.config('T')
    jobs=[];conditions={};closures={}
    for j,s in enumerate(world.SITES):
        m=scenes[s]
        legs=plans[s]
        require(m['id']==s and layout.planner.allowed(m,layout.area(True),legs),'plan')
        closures[s]=dict(legs=legs,status='SIMULATE',cells=[layout.area(False)],reservation=layout.area(True))
        for tag,key,speed,_ in study.prior.base.scenarios('avoid'):
            if key!='clear' and s not in world.FULL:continue
            kind='avoid_'+tag
            c=study.prior.setup(dict(m,id="S"+str(601+j)),legs,kind,key,speed)
            conditions.setdefault(kind,{})[s]=c
            jobs.append([s,kind,'lookout'])
    mode=load(HERE/'切换选择.json')['mode']
    require(mode=='long' and len(jobs)==56,'frozen plan')
    cfg=dict(d,maps=scenes,conditions=conditions,closures=closures,jobs=jobs,layout='holdout')
    sequence=[(s,k,name) for s,name,arm in jobs for k in ('base',mode)]
    files=[*root.glob('*'),HERE/'新图计划.md',HERE/'切换选择.json',Path(__file__),Path(world.__file__)]
    pins={p.relative_to(HERE.parents[2]).as_posix():sha(p) for p in files}
    return {'U':cfg},sequence,pins

if __name__=='__main__':
    cfg,tasks,extra=freeze()
    batch.launch(Path(sys.argv[1]),cfg,tasks,int(sys.argv[2]),extra)
