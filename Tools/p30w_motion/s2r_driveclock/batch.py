"""Audit each map as an independent offline order, never resume a stopped queue."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .agent import dispatch
from .patrol_evidence import SITES,require
from .metrics import output

def audit(site):
    item=dispatch('replay-queue',[site])
    require(item['device'] is False and item['authorized'] is False and not item.get('error') and
            not item['pending'] and len(item['results'])==1,'offline proof')
    r=item['results'][0]
    before,after=r['receipts']
    require(before['ms']==0 and after['ms']==5.5 and before['trace']!=after['trace'],'pair')
    return dict(site=site,mode=r['proposal'],state=item['state'],rejected=' '.join(r['rejected']) or 'none',
          approvals=r['approved'],unknown=r['unknown'],retries=r['restarts'],baseline=before['trace'],
          pressure=after['trace'],camera=after['rgb'],offline=1)

if __name__=='__main__':
    dest=Path(sys.argv[1])
    with ProcessPoolExecutor(4) as pool:items=list(pool.map(audit,SITES))
    output(dest,'逐图调度',items)
    print(len(items),[x['site'] for x in items if x['state']!='COMPLETED'])
