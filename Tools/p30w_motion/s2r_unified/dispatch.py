"""Offline queue only. Fresh physics and recorded-evidence replay remain separate."""
import json,sys,subprocess
from pathlib import Path
from unittest.mock import patch
from s2r_wheelhold.dispatch import queue,DYNAMIC,SCHEDULE
from s2r_pairpath.schedule import plan
from s2r_pairpath.atlas import read,digest,require
from .run import HOME,SITES,TAGS
from . import long_check,resume_check,resume

PROFILES=TAGS+('four','seven','pauseR','pauseC')

def evaluate(profile,sites,receipt):
    require(profile in PROFILES,'unknown profile')
    with patch.dict(SCHEDULE,{DYNAMIC:SITES}):
        result=queue(sites,receipt)
    return dict(result,live_provider=False,profile=profile,rx20_hypothesis=profile!='native',
        transit=False,device=False,authorized=False)

def receipt(site,tag,r,visits,accepted):
    keys=('site','profile')
    require((r['site'],r['profile'])==(site,tag) and
        all((v['site'],v['profile'])==(site,tag) for v in visits),'mixed evidence')
    require(int(r['visits'])==len(visits) and [int(v['station']) for v in visits]==list(range(1,len(visits)+1)),
            'unordered station evidence')
    return dict(site=site,device=False,qualified=int(int(r['qualified']) and site in accepted),
        completed=int(r['complete']),panels=len(visits),approved=sum(int(v['within']) for v in visits),
        restarts=int(r['restarts']),unknown=int(bool(r['first_unknown_ms'])),provider=r['mode'],
        trace=r['trace'],terminal=r['reason'],prior_both=int(site in accepted),
        fault_ms=int(r['fault_ms']) if r['fault_ms'] else None,
        alert_ms=int(r['alert_ms']) if r['alert_ms'] else None)

def module(tag,s):
    if tag in ('pauseR','pauseC'):return 'resume' if (s,tag) in resume.JOBS else 'expand'
    if tag in ('four','seven'):return 'long'
    return 'run'

def simulate(base,s,tag):
    folder=base/'日志'
    folder.mkdir(exist_ok=True)
    log=folder/(s+'_'+tag+'.log')
    with log.open('x') as fd:
        p=subprocess.run([sys.executable,'-Bu','-m','s2r_unified.'+module(tag,s),str(base/'试验'),s,tag],
            stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
    with log.with_suffix('.log.rc').open('x') as fd:print(p.returncode,file=fd)
    p.check_returncode()
    return (resume_check if tag in ('pauseR','pauseC') else long_check).score(base,s,tag)

def submit(tag,sites,new=None):
    require(tag in PROFILES,'unregistered')
    pause=tag in ('pauseR','pauseC')
    base=HOME/'恢复' if pause else HOME
    accepted=plan()[1]
    records=read(base,'巡检/等帧' if pause else '巡检/执行')
    stops=read(base,'巡检/到站')
    filename='巡检/等帧.csv' if pause else '巡检/执行.csv'
    pins=json.loads((HOME/'排单依据.json').read_text())
    for rel in (filename,'巡检/到站.csv'):
        f=base/rel
        require(digest(f)==pins[str(f.relative_to(HOME))],'changed table')
    def run(site):
        r,=[x for x in records if x['profile']==tag and x['site']==site]
        v=[x for x in stops if x['profile']==tag and x['site']==site]
        folder=base/'试验'/tag/'4/ok'/site
        f=folder/r['source']
        require(f.resolve().is_relative_to(folder.resolve()) and f.name=='trace.npz' and digest(f)==r['trace']
           and all(digest(folder/'单穿'/k)==r[col] for k,col in [('camera.npz','clock_sha'),('unified.npz','monitor')])
           and digest(next(folder.rglob('*-rgb.npz')))==r['rgb_sha']
           and (not pause or digest(folder/'单穿/pause.npz')==r['wait_sha'])
           and all(digest(f.with_name('station'+z['station']+'.png'))==z['photo'] for z in v),'altered inputs')
        if new is not None:
            fresh,_,results=simulate(new,site,tag)
            def norm(row):return {key:str(value) if value is not None else '' for key,value in row.items()}
            require(norm(fresh)==r and [norm(z) for z in results]==v,'changed rerun')
        return receipt(site,tag,r,v,accepted)
    return dict(evaluate(tag,sites,run),fresh=new is not None,
        held_by_prior=[s for s in SITES if s not in accepted])

def pin():
    files=['巡检/执行.csv','巡检/到站.csv','恢复/巡检/等帧.csv','恢复/巡检/到站.csv']
    with (HOME/'排单依据.json').open('x') as f:json.dump({k:digest(HOME/k) for k in files},f,indent=2,ensure_ascii=False)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    require(mode in ('dispatch','schedule','replay-queue'),'syntax')
    dest=None
    if mode=='dispatch':
        dest=Path(args.pop(0)).absolute()
        dest.mkdir()
    if mode=='schedule':
        require(len(args)<=1,'one profile')
        args=[args[0] if args else 'native',*plan()[1]]
    out=submit(args[0],args[1:],dest)
    print(json.dumps(out,ensure_ascii=False,indent=2))
    sys.exit(2 if 'error' in out else (0 if out['state']=='COMPLETED' else 3))
