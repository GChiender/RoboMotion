"""Supplementary sealed experiment for near entries and lateral nuisance stops."""
import sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from . import run,sector
from .run import entry,HERE,e,sha,write,require
BASE=run.config

def config(cfg,s,k):
    c=BASE(cfg,s,k)
    if k=='near':c.update(target=True,kind='sudden',distance=cfg['distances'][s])
    return c

def design():
    cfg,model=run.design()
    cfg.update(distances={s:[.65,.68,.71,.74][j%4] for j,s in enumerate(run.SITES)},
        amendment={p.name:sha(p) for p in (HERE/'near.md',Path(__file__),Path(sector.__file__))},
        jobs=[[s,k,'sector'] for s in run.SITES for k in run.KINDS]+
             [[s,'near',a] for s in run.SITES for a in ('prior','wide','slow','sector')])
    cfg['actions']=dict(cfg['actions'],sector=.10)
    return cfg,model
def job(args):
    dest,_,cfg,s,k,a=args
    def observe(arm,pose,point):
        return sector.visible(pose,point) if arm=='sector' else sector.clear(arm,pose,point)
    with patch.object(run,'config',config),patch.dict(entry.CAP,sector=.10),patch.object(entry,'clear',observe):
        result=run.job(args)
    write(dest/k/a/(s+'-run.json'),result)
    print('DONE',s,k,a,flush=True)
    return result
def launch(dest,n):
    cfg,model=design()
    dest.mkdir()
    write(dest/'设计.json',cfg)
    for s,k,a in cfg['jobs']:
        folder=dest/k/a/'mask/alert'
        if not folder.exists():e.previous.sim.tx.prepare(folder,cfg['maps'])
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(job,[(dest,model,cfg,*key) for key in cfg['jobs']]))
    write(dest/'回执.json',rows)

if __name__=='__main__':launch(Path(sys.argv[1]),int(sys.argv[2]))
