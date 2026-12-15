"""Launch complete MuJoCo missions from time zero. No online provider or device."""
from pathlib import Path
from unittest.mock import patch
import sys
from s2r_frontier import age
from s2r_arrival import pulse
from s2r_sweep import study as prior
from .proof import OLD,PIN,PLANS,HERE,require,read,sha,load
from . import hold
runs=prior.runs
write=prior.write

def frozen():
    return {str(p.name):sha(p) for p in [HERE/'plan.md',HERE/'排程.md',HERE/'筛查/筛查.csv',
       Path(__file__),Path(hold.__file__),Path(age.__file__),Path(pulse.__file__),Path(prior.__file__)]}

def schedule(plan):
    require(sha(OLD/'SHA256SUMS')==PIN,'baseline')
    f=OLD/PLANS[plan]/'设计.json'
    require(sha(f)+'  '+str(f.relative_to(OLD)) in (OLD/'SHA256SUMS').read_text().splitlines(),'design')
    d=load(f)
    screening=read(HERE/'筛查/筛查.csv')
    chosen={(r['site'],r['kind']) for r in screening if r['plan']==plan and int(r['trigger'])>=0}
    cases={s for s,k in chosen}
    jobs=[j for j in d['jobs'] if tuple(j[:2]) in chosen or j[0] in ('S601','S632') or j[0] in cases and j[1]=='avoid_clear']
    require(len(chosen)==(3 if plan=='standard' else 26),'screen')
    return dict(d,jobs=jobs,coast=frozen(),parent=PIN,source_sha=sha(f),keeper='pulse')

def model():
    _,m=runs.run.design()
    return m

def timed(args):
    with patch.object(age,'delayed',hold.candidate):
        return prior.job(args)

def launch(out,cfg,n):
    m=model()
    worker=timed if cfg['keeper']=='pulse' else prior.job
    print('starting',str(out),len(cfg['jobs']),flush=True)
    with patch.object(runs,'design',lambda:(cfg,m)),patch.object(runs,'job',worker):
        runs.launch(out,n)

if __name__=='__main__':
    launch(Path(sys.argv[1]),schedule(sys.argv[2]),int(sys.argv[3]))
