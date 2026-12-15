"""Intervene at the virtual station camera only. All other sensors remain causal."""
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from . import inspection,trial
from .inspection import panel,Reader
from .trial import run,HERE,require,sha
from s2r_jointloop import mission as sim

SCENES={
 'normal':(2,'normal','clean'),'red1':(1,'alarm','clean'),'red3':(3,'alarm','clean'),
 'occluded':(2,'alarm','cover'),'falsegreen':(2,'alarm','decoy'),'both':(2,'alarm','conflict'),
 'damage':(2,'normal','damage'),'stuck':(2,'alarm','stuck'),
 'replay':(2,'alarm','repeat'),'identical':(2,'normal','repeat')}
SITES=['V901','V905']
def source(site,batch):
    method,name=batch.split('_')
    require(method in ('base','guard') and site in SITES,'fixture')
    idx,label,variant=SCENES[name]
    return [dict(n=i,expected=label if i==idx else 'normal',variant=variant if i==idx else 'clean',
        seed=9140000+int(site[1:])*100+i) for i in (1,2,3)]

def frames(plan):
    last=None
    for p in plan:
        if p['variant']=='repeat':
            require(last is not None,'no previous frame')
            im=last.copy()
        else:im=panel.make(p['expected'],p['seed'],p['variant'],p['n'],True)
        last=im.copy()
        yield im

def pins():
    return {p.name:sha(p) for p in (Path(__file__),Path(panel.__file__),Path(inspection.__file__),HERE/'面板计划.md')}

def design():
    ref=trial.design('原段')
    d=deepcopy(ref['cases']['clear_forecast'])
    jobs=[];cases={}
    d['tasks']=d['cfg']['jobs']=[[s,'avoid_clear','lookout'] for s in SITES]
    for name in SCENES:
        for method in ('base','guard'):
            k=method+'_'+name
            cases[k]=d
            for s in SITES:jobs.append([k,s,'avoid_clear','forecast',50,.55,False])
    return dict(ref,cases=cases,jobs=jobs,group='面板',fixture=pins())

original=run.one
def one(args):
    batch,site=args[-1][:2]
    plan=source(site,batch)
    images=frames(plan)
    def draw(_policy,_seed):return next(images)
    reader=Reader(batch.startswith('guard_'))
    save=sim.write
    def log(path,rec):
        # The inherited normal camera harness tags every picture normal.
        # Restore actual fixture truth for scoring only, after all decisions.
        if path.name=='review.json':
            for c in rec['checks']:
                meta=plan[c['station']-1]
                c.update(expected=meta['expected'],variant=meta['variant'],fixture_seed=meta['seed'])
        elif path.name=='case.json':
            rec.update(fixture='external:'+batch)
        save(path,rec)
    with patch.object(sim.gc,'panel',draw),patch.object(sim.gc,'classify',reader.vote),patch.object(sim,'write',log):
        return original(args)

def invoke(root,n,spec):
    with patch.object(run,'one',one):trial.invoke(root,n,spec)
    require(pins()==spec['fixture'],'changed fixture')

if __name__=='__main__':invoke(Path(sys.argv[1]),int(sys.argv[2]),design())
