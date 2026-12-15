"""Run isolated offline comparison jobs. Conditions and observations come from s2r_refuge."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
from functools import partial
import sys,math
from s2r_refuge import study
from s2r_refuge.study import HERE as BASE,previous,read,sha,load,write,require
from s2r_watch.missions import sim
from . import aim

HERE=BASE.parents[1]/'task_p30w_s2r_passage/aim'
DEV=('R519','R528')
MODES=('cap','yaw','mix')
ALL=study.planner.SITES

def configure():
    cfg,model=study.design()
    require(cfg==load(BASE/'巡检/设计.json'),'baseline drift')
    return cfg,model


def activate(cfg,site,mode,verify=False):
    lib=sim.gc.variant
    prior=lib.adjust
    scene=cfg['maps'][site]
    goals=[scene['start'],*scene['points']]
    def approach(tag,q,goal,h,start,cmd):
        orig=prior(tag,q,goal,h,start,cmd)
        return aim.solve(mode,q,goal,h,goals,orig)
    return patch.object(lib,'adjust',approach)


def execute(task):
    root,cfg,model,site,mode,case=task
    work=root/mode
    key=[site,case,'lookout']
    with activate(cfg,site,mode):
        rec=previous.job((work,model,cfg,*key))
    src=next((work/case/'lookout').rglob(site+'_sr9_flat_clean/trace.npz'))
    raw=load(src.with_name('review.json'))
    margins=[5.-x['result']['error_deg']-x['result']['yaw_pad_deg'] for x in raw['geometry']]
    print('DONE',mode,site,case,raw['reason'],len(raw['replies']),round(min(margins,default=-999.),4),raw['events'][-1]['ms'],flush=True)
    return rec


def cases(stage,choice):
    if stage=='dev':return [[s,m,'direct_clear'] for m in (*MODES,'base') for s in DEV]
    if stage=='test' and choice in MODES:
        return [[s,choice,'direct_clear'] for s in ALL if s not in DEV]+[[s,choice,k] for s in DEV for k in ('direct_plus','direct_minus')]
    raise ValueError('unknown batch')


def launch(root,stage):
    cfg,model=configure()
    choice=load(root/'选择.json')['choice'] if stage=='test' else None
    tasks=cases(stage,choice)
    root.mkdir(exist_ok=True)
    files=[Path(__file__),Path(aim.__file__),HERE/'plan.md',BASE/'巡检/设计.json',BASE/'核验/任务.csv']
    write(root/(stage+'-inputs.json'),dict(tasks=tasks,device=False,input={p.name:sha(p) for p in files}))
    for s,m,k in tasks:
        base=root/m/k/'lookout'
        require(not (base/(s+'-run.json')).exists(),'duplicate')
        f=base/'mask/alert'
        if not f.exists():previous.ex.e.previous.sim.tx.prepare(f,cfg['maps'])
    with ProcessPoolExecutor(6) as pool:
        jobs={pool.submit(execute,(root,cfg,model,*t)):t for t in tasks}
        for job in as_completed(jobs):
            try:job.result()
            except Exception as e:
                print('FAILED',jobs[job],repr(e),repr(e.__cause__),flush=True)
        write(root/(stage+'-outputs.json'),[j.result() for j in jobs])

if __name__=='__main__':launch(Path(sys.argv[1]),sys.argv[2])
