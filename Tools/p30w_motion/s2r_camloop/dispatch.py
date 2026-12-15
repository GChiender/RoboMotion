"""Run one offline order at a time, verify its raw data and retain earlier vetoes."""
from pathlib import Path
from unittest.mock import patch
import json,subprocess,sys,os
import numpy as np
from s2r_wheelhold.dispatch import queue,SCHEDULE,DYNAMIC
from s2r_crossdepth import orders
from . import audit
from .report import IDS,csvrows,PROFILES,HERE,prev,load,require,BASE,sha

def execute(profile,sites,get):
    if profile not in PROFILES or not sites or not set(sites)<=set(IDS) or len(set(sites))!=len(sites):
        raise ValueError('select one clock and distinct V701 to V732')
    with patch.dict(SCHEDULE,{DYNAMIC:IDS}):
        report=queue(sites,get)
    return dict(report,profile=profile,hypothetical=profile!='native',live_provider=False)

def submit(profile,sites,dest=None):
    require(sha(prev.HERE.parent/'SHA256SUMS')==BASE,'parent')
    def receipt(s):
        old,=[r for r in csvrows(prev.HERE/'巡检/执行.csv') if r['site']==s and r['arm']=='4']
        prior=orders.gate(load(prev.HERE/'重评'/(s+'.json')))
        require(prior['site']==s and prior['candidate']==old['trace'],'different task')
        root=HERE
        if dest is not None:
            root=dest
            subprocess.run(['bash',str(HERE/'batch.sh'),str(root),'1',s],check=True,env=dict(os.environ,CLOCK_PROFILES=profile),
                stdin=subprocess.DEVNULL,stdout=sys.stderr)
        with patch.object(audit,'HERE',root):
            row,stops,zone=audit.trial((profile,s,old))
        expected,=[r for r in csvrows(HERE/'巡检/执行.csv') if r['site']==s and r['profile']==profile]
        require({k:str(v) if v is not None else '' for k,v in row.items()}==expected,'changed replay')
        p=root/'试验'/profile/'4/ok'/s/row['source']
        with np.load(p) as z:unknown=int(np.any(z['observations'][:,13:15]==2,axis=1).sum())
        return dict(site=s,device=False,qualified=int(row['approved'] and prior['combined']),
            prior_both=prior['combined'],completed=row['complete'],unknown=unknown,
            restarts=int(row['resume_ms'] is not None),panels=len(stops),approved=sum(v['within'] for v in stops),
            provider=row['mode'],terminal=row['reason'],trace=row['trace'],fault_ms=row['fault_ms'])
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
