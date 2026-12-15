"""Offline job queue. Stop on the first incomplete mission, including post-return failures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,json,subprocess,sys
from s2r_foresight.panel import Ticket,Contact,invalid,MAX_MS
from .audit import HERE,DYNAMIC,SCHEDULE,sha,grade,load,require

REGISTER='3a2dbb1a4de5acfdc41713a3da01bd0fc3c28107e8a0e5ef6ece0fc184599ac9'

def window(site,rec):
    """Timing diagnostic only. Never changes a recorded decision or retries a rejection."""
    t=Ticket(site,rec['slot'],rec['action'],rec['captured'])
    samples=rec['samples']
    if len(samples)!=2 or any(r['same'] is not True for r in samples):return None
    packets=tuple(Contact(t,r['source'],r['sequence'],r['at'],r['rx'],r['running'],r['tripped']) for r in samples)
    first=packets[-1].receive_ms
    last=min(t.issued_ms+MAX_MS,packets[-1].sample_ms+200)
    if first>last or invalid(t,first,packets) or invalid(t,last,packets):return None
    return dict(first_ms=first,last_ms=last,early_ms=max(0,first-rec['decision']))

def job(base,s):
    manifest=HERE/'对照/巡检.csv'
    require(sha(manifest)==REGISTER,'trial register')
    with manifest.open(encoding='utf-8-sig') as f:
        expected,=(r for r in csv.DictReader(f) if r['site']==s and r['arm']==DYNAMIC)
    r,v=grade((base,DYNAMIC,s,'audit'))
    require({k:str(val) for k,val in r.items()}==expected,'changed evidence')
    with (base/DYNAMIC/s/'核验/单穿.csv').open(encoding='utf-8-sig') as f:
        raw,=csv.DictReader(f)
    decisions=load(base/r['receipt_path'])['decisions']
    return dict(site=s,device=False,qualified=int(r['qualified']),completed=int(r['complete']),
        unknown=int(r['unknown']),restarts=int(raw['restarts']),panels=int(r['panels']),
        approved=sum(e['approved'] for e in v),provider=r['provider'],terminal=r['reason'],
        trace=r['trace'],rgb=r['rgb'],timing=[window(s,d) for d in decisions])

def simulate(s):
    with TemporaryDirectory(prefix='wheelhold-job-') as tmp:
        base=Path(tmp)
        subprocess.run([sys.executable,'-Bu','-m','s2r_wheelhold.patrol','single',str(base),DYNAMIC,s],
            check=True,stdout=sys.stderr)
        return job(base,s)

def queue(sites,trial):
    if not sites or not set(sites)<=set(SCHEDULE[DYNAMIC]) or len(set(sites))!=len(sites):
        raise ValueError('choose unique K601 through K632')
    summary=dict(state='REVIEW',model=DYNAMIC,planned=sites,results=[],pending=list(sites),
                 simulation=True,device=False,authorized=False)
    required=dict(qualified=1,panels=3,approved=3,completed=1,unknown=0,restarts=1)
    for s in sites:
        summary['pending'].pop(0)
        try:
            item=trial(s)
            if item['site']!=s or item['device'] is not False:raise ValueError('wrong scope')
            summary['results'].append(item)
            if any(type(item[k]) is not int or item[k]!=v for k,v in required.items()):return summary
        except Exception as exc:
            summary['error']=dict(site=s,kind=type(exc).__name__)
            return summary
    summary['state']='COMPLETED'
    return summary

def review(s):
    return job(HERE/'回场',s)

if __name__=='__main__':
    mode,*sites=sys.argv[1:]
    report=queue(sites,{'dispatch':simulate,'replay-queue':review}[mode])
    print(json.dumps(dict(report,mode=mode),ensure_ascii=False,indent=2))
    sys.exit(0 if report['state']=='COMPLETED' else 3)
