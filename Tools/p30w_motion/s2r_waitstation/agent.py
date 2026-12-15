"""Isolated simulator queue with per-mission evidence checks and a latched review."""
import csv,json,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_wheelhold.dispatch import queue
from .scene import HERE,roster,require,sha
from .audit import evaluate

REGISTER="8cc51a5f1b7848c68c527d0824675add37711b332f11c4ba5d386865dfad71a6"

def review(root,k,s):
    ledger=HERE/'评估/巡检.csv'
    require(sha(ledger)==REGISTER,'frozen simulations')
    with ledger.open(encoding='utf-8-sig') as f:
        stored,=(v for v in csv.DictReader(f) if v['site']==s and v['arm']==k)
    r,checks,_=evaluate((root,k,s,False))
    require({a:str(b) for a,b in r.items()}==stored and r['device']==0,'reproduction')
    return dict(site=s,device=False,qualified=r['qualified'],completed=r['complete'],approved=r['approvals'],
        panels=r['panels'],unknown=r['unknown'],restarts=r['retries'],terminal=r['reason'],
        trace=r['trace'],rgb=r['rgb'],provider=r['provider'],shaft=r['shaft'],contact=r['contact'],
        stations=[{field:v[field] for field in ('station','delay_ms','packets','pulses','reason','approved','drift_mm')} for v in checks])

def dispatch(op,k,sites):
    if op not in ('dispatch','replay-queue') or not sites or any((k,s) not in roster() for s in sites):
        raise ValueError('choose a frozen K601–632 simulation or matching offline fault pair')
    def run(s):
        if op=='replay-queue':return review(HERE/'试验',k,s)
        with TemporaryDirectory(prefix='sim-receipts-') as d:
            subprocess.run([sys.executable,'-Bu','-m','s2r_waitstation.scene',d,k,s],check=True,stdout=sys.stderr)
            return review(Path(d),k,s)
    return dict(queue(sites,run),source=op,scenario=k,contacts='synthetic',proposals='offline_script')
if __name__=='__main__':
    op,k,*sites=sys.argv[1:]
    report=dispatch(op,k,sites)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    sys.exit(0 if report['state']=='COMPLETED' else 3)
