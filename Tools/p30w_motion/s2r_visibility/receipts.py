"""Recover completed receipts from immutable simulation outputs, allowing only absent jobs to run."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,sys
from . import run
from .rooms import TEST
from s2r_rgb.inputs import require,sha,write

def read(p):
    with p.open() as fp:
        return json.load(fp)

def frozen(src,dest):
    cfg,model=run.plan(src)
    old=read(dest/'冻结.json')
    if cfg['sha']['run.py']!=old['sha']['run.py']:
        prior=TEST/'source-before.py'
        require(sha(prior)==old['sha']['run.py'] and
            prior.read_text().replace("['row']['npz']","['row']['trace']")==Path(run.__file__).read_text(),'unexpected patch')
        cfg['sha']['run.py']=old['sha']['run.py']
    require(json.loads(json.dumps(cfg))==old,'input mismatch')
    return old,model

def receipt(dest,site,variant):
    folder=dest/variant/'alert'
    row=read(folder/(site+'.json'))['item']['item']['entry']['row']
    sub=folder/'sync100/late/45/normal'/row['folder']
    result=read(sub/'result.json')
    require(row['site']==site and result['npz']==row['trace']==sha(sub/result['name']/'trace.npz'),'recording')
    return dict(site=site,variant=variant,trace=row['trace'],exposure=sha(folder/(site+'-rgb.npz')),
       samples=sha(folder/(site+'-samples.json')),result=sha(folder/(site+'.json')))

def finish(src,dest,n):
    cfg,model=frozen(src,dest)
    missing=[]
    for site,variant in cfg['jobs']:
        folder=dest/variant/'alert'
        if not (folder/(site+'-rgb.npz')).exists():
            require(not list(folder.rglob(site+'*')),'partial '+site)
            missing.append((dest,model,cfg['model']['margin'],site,variant))
            continue
        rec=receipt(dest,site,variant)
        file=folder/(site+'-receipt.json')
        if file.exists():require(read(file)==rec,'receipt changed')
        else:write(file,rec)
    print('completed',len(cfg['jobs'])-len(missing),'not previously started',len(missing))
    if missing:
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(run.job,missing))
    receipts=[receipt(dest,s,v) for s,v in cfg['jobs']]
    for rec in receipts:
        require(read(dest/rec['variant']/'alert'/(rec['site']+'-receipt.json'))==rec,'verify')
    write(dest/'回执.json',receipts)
    print('verified',len(receipts))

if __name__=='__main__':finish(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
