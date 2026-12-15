"""An earlier, observed graph pause. No physical output."""
import sys
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
from s2r_reentry import formal,novel,run,short
from s2r_reentry.run import require,sha,load
from . import relay
from .context import HERE

def pins():
    return {p.name:sha(p) for p in [HERE/'plan.md',Path(__file__),Path(relay.__file__),Path(short.__file__),
           Path(run.old.baseline.restart.__file__)]}

def closer(spec):
    cases=spec['cases']
    for key in list(cases):
        d=cases[key]=deepcopy(cases[key])
        cfg=d['cfg']
        for site,m in cfg['maps'].items():
            c=cfg['closures'][site]
            short.move(m['start'],c['legs'])
            require(novel.geom.planner.allowed(m,c['reservation'],c['legs']),'route')
        for s,k,_ in d['tasks']:run.geometry(d,s,k)
    return spec

def design(stage):
    if stage=='突现':
        old=formal.design('truncated')
    else:
        require(stage in ('原段','短段'),'group')
        old=novel.design()
    f=run.HERE/('突现' if stage=='突现' else '留出')
    require(old==load(f/'设计.json'),'original')
    jobs=[j for j in old['jobs'] if j[3]=='forecast']
    spec=dict(old,group=stage,jobs=jobs,cases={k:v for k,v in old['cases'].items() if 'forecast' in k},
        relay=pins(),baseline=sha(f/'回执.json'))
    return closer(spec) if stage=='短段' else spec

def invoke(root,n,spec):
    with patch.object(run,'Bus',relay.Relay):
        formal.invoke(root,n,spec)
    require(spec['relay']==pins(),'inputs drift')

if __name__=='__main__':
    root=Path(sys.argv[1]);invoke(root,int(sys.argv[2]),design(root.name))
