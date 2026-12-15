"""Offline dispatch against the registered simulations. No online or device actions."""
from pathlib import Path
import sys,json,subprocess
from unittest.mock import patch
from s2r_wheelhold.dispatch import queue,SCHEDULE,DYNAMIC
from s2r_pairpath.schedule import plan
from .run import HERE,SITES,JOBS
from .audit import score,csvrows,require

def extended(tag,sites):
    from .dwell import tasks
    from .dwell_check import examine
    if not sites or any((tag,s) not in tasks() for s in sites):raise ValueError('unregistered scenario')
    prior=plan()[1]
    def receipt(s):
        r=examine(HERE,tag,s)
        expected,=[v for v in csvrows(HERE/'巡检/长重复.csv') if v['arm']==tag and v['site']==s]
        require({k:str(v) if v is not None else '' for k,v in r.items()}==expected,'changed extended result')
        require(r['reason']=='camera_stuck' and r['fault_ms'] is not None,'unconfirmed stop')
        return dict(site=s,device=False,prior_both=int(s in prior),qualified=0,completed=0,
            trace=r['trace'],terminal=r['reason'],
            fault_ms=r['fault_ms'],quiet_ms=r['quiet_ms'])
    with patch.dict(SCHEDULE,{DYNAMIC:SITES}):out=queue(sites,receipt)
    return dict(out,profile=tag,live_provider=False,rx20_hypothesis=True,route_reset=True)

def submit(tag,sites,base=HERE,*,fresh=False,register=True):
    if tag in ('late','retry') and not fresh:return extended(tag,sites)
    if tag in ('shadow','still') or not sites or len(sites)!=len(set(sites)) or any((s,tag) not in JOBS for s in sites):
        raise ValueError('choose clean/front/rear/both with distinct registered sites')
    allowed=plan()[1]
    def receipt(s):
        if fresh:
            log=base/'日志'/(s+'_'+tag+'.log')
            log.parent.mkdir(exist_ok=True)
            with log.open('x') as fd:
                p=subprocess.run([sys.executable,'-Bu','-m','s2r_frameguard.run',str(base/'试验'),s,tag],
                    stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
            with log.with_suffix('.log.rc').open('x') as rc:print(p.returncode,file=rc)
            p.check_returncode()
        row,c,v=score(base,s,tag)
        if register:
            expected,=[z for z in csvrows(HERE/'巡检/执行.csv') if z['profile']==tag and z['site']==s]
            require({k:str(x) if x is not None else '' for k,x in row.items()}==expected,'changed simulation')
        return dict(site=s,device=False,prior_both=int(s in allowed),qualified=int(row['qualified'] and s in allowed),
            panels=len(v),approved=sum(r['within'] for r in v),completed=row['complete'],
            unknown=int(row['first_unknown_ms'] is not None),restarts=row['restarts'],trace=row['trace'],
            terminal=row['reason'],fault_ms=row['fault_ms'],quiet_ms=row['quiet_ms'],provider=row['mode'])
    with patch.dict(SCHEDULE,{DYNAMIC:SITES}):out=queue(sites,receipt)
    return dict(out,profile=tag,live_provider=False,rx20_hypothesis=True,route_reset=True)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    require(mode in ('dispatch','schedule','replay-queue'),'invalid command')
    dest=HERE
    if mode=='dispatch':
        dest=Path(args.pop(0)).absolute()
        dest.mkdir()
    if mode=='schedule':
        require(len(args)==1,'choose exactly one treatment')
        args+=plan()[1]
    result=submit(args[0],args[1:],dest,fresh=mode=='dispatch')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    sys.exit(0 if result['state']=='COMPLETED' else 3)
