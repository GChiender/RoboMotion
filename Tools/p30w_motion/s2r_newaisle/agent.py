"""Explicitly offline. A rejected or incomplete three-run inspection cannot start a new one."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,subprocess,sys
from s2r_wheelhold.dispatch import queue,SCHEDULE,DYNAMIC
from .assess import group
from .design import ARMS,IDS,HERE,require,load,sha
from .closure import merge

def simulate(site):
    with TemporaryDirectory(prefix='three-aisle-') as temp:
        root=Path(temp)
        def launch(arm):
            subprocess.run([sys.executable,'-Bu','-m','s2r_newaisle.trial',temp,arm,site],
                    check=True,stdin=subprocess.DEVNULL,stdout=sys.stderr)
        with ThreadPoolExecutor(3) as pool:list(pool.map(launch,ARMS))
        return group(root,site,False)

def dispatch(mode,sites,get):
    require(mode in ('replay-queue','dispatch','missing-test') and sites and
            set(sites)<=set(IDS) and len(set(sites))==len(sites),'distinct V701 to V732 only')
    def process(site):
        entries=get(site)
        record=merge(entries)
        require(record['site']==site,'different site')
        return dict(site=site,device=False,qualified=record['approved'],proposal=record['mode'],
            rejected=record['rejected'],panels=min(r['panels'] for r in entries),
            approved=min(r['approvals'] for r in entries),completed=min(r['complete'] for r in entries),
            unknown=max(r['unknown'] for r in entries),restarts=max(r['restarts'] for r in entries),
            trace=[r['trace'] for r in entries],home_mm=[r['home_mm'] for r in entries])
    with patch.dict(SCHEDULE,{DYNAMIC:IDS}):
        response=queue(sites,process)
    return dict(response,arms=list(ARMS),proposal_source='offline_scripts',service=False,method=mode)

def run(mode,sites):
    def get(site):
        if mode=='missing-test':
            raise FileNotFoundError('offline simulation of missing receipt')
        rows=simulate(site) if mode=='dispatch' else group(HERE/'试验',site,False)
        doc=load(HERE/'三组重评'/(site+'.json'))
        require(doc['site']==site and list(rows)==doc['evidence'] and
            doc['criteria']==sha(Path(__file__).with_name('closure.py')) and
            doc['source']==sha(Path(__file__).with_name('assess.py')),'evidence mismatch')
        return rows[1]
    return dispatch(mode,sites,get)
if __name__=='__main__':
    result=run(sys.argv[1],sys.argv[2:])
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    sys.exit(0 if result['state']=='COMPLETED' else 3)
