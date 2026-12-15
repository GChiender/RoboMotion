"""Queue requiring both baseline and wheel-delay stress receipts. No hardware or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,subprocess,gzip
from s2r_wheelhold.dispatch import queue
from .context import HERE

FIELDS=dict(qualified=1,panels=3,approvals=3,complete=1,unknown=0,restarts=1)

def merge(site,reports):
    if len(reports)!=2:raise ValueError('baseline and pressure required')
    rejected=[]
    for source,row in zip(('baseline','pressure'),reports):
        if any(type(row.get(k)) is not int or row[k]<0 for k in FIELDS):raise ValueError('bad receipt')
        if any(row[k]!=expected for k,expected in FIELDS.items()):rejected.append(source)
    return dict(site=site,device=False,qualified=int(not rejected),rejected=rejected,
                panels=min(m['panels'] for m in reports),approved=min(m['approvals'] for m in reports),
                completed=min(m['complete'] for m in reports),unknown=max(m['unknown'] for m in reports),
                restarts=max(m['restarts'] for m in reports))

def review(root,s):
    from .patrol_evidence import paired,serialize,sha,require
    from .patrol_tables import reduce_site
    from .context import EVIDENCE
    manifest=HERE/'调度摘要.sha256'
    require(sha(manifest)==EVIDENCE,'manifest')
    p=HERE.parent/'patrol/精简记录'/(s+'.json.gz')
    require(sha(p)+'  '+str(p.relative_to(HERE.parents[2]))+'\n' in manifest.read_text(),'frozen reference')
    data=paired(root,s)
    require(serialize(data)==gzip.decompress(p.read_bytes()),'changed mission')
    reduce_site(data)
    modes=[data[k] for k in ('baseline','pressure')]
    result=merge(s,[k['report'] for k in modes])
    result.update(proposal=data['pressure']['mode'],receipts=[dict(ms=ms,
        trace=k['hashes']['trace'],rgb=k['hashes']['rgb'],unknown=k['report']['unknown'],
        approved=k['report']['approvals'],complete=k['report']['complete'],qualified=k['report']['qualified'],
        steps=k['report']['physics_steps']) for ms,k in zip((0,5.5),modes)])
    return result

def dispatch(op,sites):
    if op not in ('dispatch','replay-queue'):raise ValueError('offline tasks only')
    def trial(s):
        if op=='replay-queue':return review(HERE/'试验',s)
        with TemporaryDirectory(prefix='wheel-delay-check-') as folder:
            subprocess.run([sys.executable,'-Bu','-m','s2r_driveclock.patrol',folder,s],check=True,stdout=sys.stderr)
            return review(Path(folder),s)
    return dict(queue(sites,trial),source=op,baseline='archived',pressure='rerun' if op=='dispatch' else 'archived',
                contacts='synthetic',proposals='offline_script')

if __name__=='__main__':
    report=dispatch(sys.argv[1],sys.argv[2:])
    print(json.dumps(report,ensure_ascii=False,indent=2))
    sys.exit(0 if report['state']=='COMPLETED' else 3)
