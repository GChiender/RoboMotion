"""Stop-on-review simulated jobs. Revalidate raw receipts against their registered runs."""
import sys,subprocess,json
from unittest.mock import patch
from pathlib import Path
import numpy as np
from s2r_wheelhold.dispatch import queue,SCHEDULE,DYNAMIC
from .window import IDS,jobs
from .response import old,csvrows,require,evaluate,HERE

def execute(profile,sites,get):
    if not sites or len(sites)!=len(set(sites)) or any((profile,s) not in jobs() for s in sites):
        raise ValueError('choose registered sites and treatment')
    with patch.dict(SCHEDULE,{DYNAMIC:IDS}):
        report=queue(sites,get)
    return dict(report,profile=profile,hypothetical=True,live_provider=False,all_phases_verified=False)

def submit(profile,sites,dest=None):
    def receipt(s):
        root=HERE
        if dest is not None:
            root=dest
            log=root/'日志'/(s+'_'+profile+'.log')
            log.parent.mkdir(exist_ok=True)
            with log.open('x') as stream:
                p=subprocess.run([sys.executable,'-Bu','-m','s2r_pairpath.window',str(root/'试验'),profile,s],
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            with log.with_suffix('.log.rc').open('x') as rc:print(p.returncode,file=rc)
            p.check_returncode()
        r,z,v=evaluate(root,profile,s)
        expected,=[a for a in csvrows(HERE/'巡检/执行.csv') if a['site']==s and a['profile']==profile]
        require({k:str(t) if t is not None else '' for k,t in r.items()}==expected,'changed replay')
        prior,=[a for a in csvrows(old.HERE/'巡检/工单.csv') if a['site']==s]
        require(all(prior[k]==r[k] for k in ('shape_sha256','mode','route_sha')) and
            prior['prior_both']==str(int(s not in ('V701','V707','V719','V721'))),'old veto')
        with np.load(root/'试验'/profile/'4/ok'/s/r['source']) as trace:
            unknown=int((trace['observations'][:,13:15]==2).any(axis=1).sum())
        return dict(site=s,device=False,qualified=int(r['qualified'] and int(prior['prior_both'])),
            prior_both=int(prior['prior_both']),completed=r['complete'],unknown=unknown,
            restarts=int(r['resume_ms'] is not None),panels=len(v),approved=sum(a['within'] for a in v),
            provider=r['mode'],terminal=r['reason'],trace=r['trace'],fault_ms=r['fault_ms'])
    return execute(profile,sites,receipt)
if __name__=='__main__':
    mode,*args=sys.argv[1:]
    root=None
    require(mode in ('dispatch','replay-queue'),'offline only')
    if mode=='dispatch':
        root=Path(args.pop(0)).absolute()
        root.mkdir()
    result=submit(args[0],args[1:],root)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    sys.exit(0 if result['state']=='COMPLETED' else 3)
