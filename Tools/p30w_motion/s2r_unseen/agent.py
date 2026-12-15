"""Serialize named held-out simulations and withhold all following jobs on any failed check."""
import json,sys,subprocess,re
from tempfile import TemporaryDirectory
from pathlib import Path
from s2r_scenecam.agent import accepted,stringify,detail
from s2r_frontier.bundle import safe_copy
from .run import MAIN,base,invoke
from .rooms import require,load,sha
from .rating import read,assess,ledger

PIN='65ebdaf1c535d1230e8b639a5c995fcda1013fce287c88e523644483ab982dd1'
VALID={g+'/Z'+str(i) for g in base.GROUPS for i in range(401,433)}
def rows(g):
    require(g in base.GROUPS,'unexpected scene')
    d=MAIN/'核验'
    pin=d/'证据.sha256'
    require(sha(pin)==PIN,'unsigned')
    for line in pin.read_text().splitlines():
        digest,name=line.split('  ')
        require(sha(d/name)==digest,'review manifest')
    rec=load(d/(g+'.json'))
    require(rec['group']==g and rec['missions']==32 and rec['device'] is False
        and sha(MAIN/g/'设计.json')==rec['design'] and sha(MAIN/g/'回执.json')==rec['receipt'],'receipt')
    for name,h in rec['files'].items():require(sha(d/name)==h,'review table')
    return read(d/(g+'.csv')),read(d/(g+'签收.csv'))

def inspect(job):
    require(job in VALID,'unexpected job')
    g,s=job.split('/')
    missions,votes=rows(g)
    r,=(r for r in missions if r['site']==s)
    checks=[v for v in votes if v['site']==s]
    for v in checks:
        p=(MAIN/r['source']).with_name('station'+v['station']+'.png')
        require(v['trace']==r['trace'] and v['batch']==r['batch'] and sha(p)==v['image'],'station identity')
    return dict(**detail(r),job=job,receipts=checks)

def single(job):
    wanted=inspect(job)
    g,s=job.split('/')
    spec,records=ledger(g,MAIN/g)
    i,=(i for i,j in enumerate(spec['jobs']) if j[1]==s)
    with TemporaryDirectory(prefix='unseen-run-') as dest:
        root=Path(dest)/g
        if g=='后向':
            r,=(r for r in rows('空场')[0] if r['site']==s)
            f=MAIN/r['source']
            require(f.resolve()==f and f.is_relative_to(MAIN/'空场') and sha(f)==r['trace'],'empty reference')
            safe_copy(f,root.parent/r['source'])
        invoke(root,1,[s])
        rec,=load(root/'回执.json')
        require(rec==records[i],'trajectory')
        row,votes=assess((root,spec,rec))
        require(stringify(row)==rows(g)[0][i],'full score')
        result=dict(**detail(stringify(row)),job=job,receipts=list(map(stringify,votes)))
        require(result==wanted,'different receipts')
        return dict(result,reproduced=True)

def launch(job):
    result=subprocess.run([sys.executable,'-B','-m','s2r_unseen.agent','run',job],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,check=True,text=True)
    return json.loads(result.stdout.splitlines()[-1])

def schedule(jobs,plan=inspect,run=launch):
    require(0<len(jobs)<=len(VALID) and len(set(jobs))==len(jobs) and set(jobs)<=VALID,'jobs')
    expected=[plan(k) for k in jobs]
    require(all(v['job']==k and v['device'] is False and v['authorized'] is False
                for k,v in zip(jobs,expected,strict=True)),'simulation only')
    out=dict(state='REVIEW',runs=[],remaining=list(jobs),authorized=False,device=False)
    for item in expected:
        job=item['job']
        try:
            r=run(job)
            match=r==dict(item,reproduced=True)
            votes=r['receipts']
            ok=match and r['patrol_ok'] is True and len(votes)==3 and all(
                str(v['station'])==str(i) and str(v['accepted'])=='1' and re.fullmatch('[0-9a-f]{64}',v['image'])
                for i,v in enumerate(votes,1))
            entry=dict(job=job,matched=match,passed=bool(ok),evidence=r if match else None)
        except Exception as exc:
            entry=dict(job=job,matched=False,passed=False,error=type(exc).__name__)
        out['runs'].append(entry)
        out['remaining'].pop(0)
        if not entry['passed']:return out
    out['state']='COMPLETED'
    return out

def fleet():
    table={g:{r['site']:r for r in rows(g)[0]} for g in base.GROUPS}
    units=[]
    for i in range(401,433):
        s='Z'+str(i)
        events=[dict(scenario=g,passed=accepted(x[s]),reason=x[s]['reason'],trace=x[s]['trace']) for g,x in table.items()]
        units.append(dict(site=s,passed=all(v['passed'] for v in events),events=events))
    return dict(device=False,authorized=False,deployment='REVIEW',proposal='scripted',maps=units)

if __name__=='__main__':
    mode=sys.argv[1]
    data=schedule(sys.argv[2:]) if mode=='queue' else {'run':single,'inspect':inspect,'fleet':fleet}[mode](*sys.argv[2:])
    print(json.dumps(data,ensure_ascii=False,allow_nan=False))
    sys.exit(3 if mode=='queue' and data['state']=='REVIEW' else 0)
