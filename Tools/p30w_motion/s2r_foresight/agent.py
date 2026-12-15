"""Local, scripted, simulation-only queue. A failed job always stops the batch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json,re,subprocess
from PIL import Image
from s2r_frontier.bundle import safe_copy
from s2r_scenecam.agent import detail,stringify
from .run import MAIN,ALT,GROUPS,bank,plan,origin,EVENTS,rating,load,sha,invoke,require
from .panel_data import Shot
from .panel_run import check
from .predict import suggest

VALID={g+'/J'+str(i) for g in GROUPS for i in range(501,541)}
MODES=('unavailable','ok','trip')

def rows(root,g):
    from .proof import PINS
    require(root in (MAIN,ALT) and g in GROUPS,'simulation only')
    d=root/'核验'
    p=d/(g+'.json')
    require(sha(p)==PINS[root.name+'/'+g],'evidence')
    a=load(p)
    require(a['device'] is False and a['group']==g and a['missions']==(6 if root==ALT else 40)
        and sha(root/g/'设计.json')==a['design'] and sha(root/g/'回执.json')==a['receipt'],'manifest')
    require(set(a['files'])=={g+'.csv',g+'签收.csv'},'tables')
    for f,h in a['files'].items():require(sha(d/f)==h,'file changed')
    return rating.read(d/(g+'.csv')),rating.read(d/(g+'签收.csv'))

def one(root,g,s):
    missions,ledger=rows(root,g)
    row,=(r for r in missions if r['site']==s)
    p=root/row['source']
    require(p.resolve()==p and p.is_relative_to(root/g) and sha(p)==row['trace'],'trajectory')
    return row,[r for r in ledger if r['site']==s]

def evidence(root,r,votes):
    p=root/r['source']
    review=p.with_name('review.json')
    require(sha(review)==r['log'],'log')
    replies={x['id']:x['ms'] for x in load(review)['replies'] if x['accepted']}
    shots=[]
    for i,v in enumerate(votes,1):
        file=p.with_name(f'station{i}.png')
        require(v['station']==str(i) and v['batch']==r['batch'] and v['trace']==r['trace'] and
                v['site']==r['site'] and sha(file)==v['image'],'station binding')
        t=int(v['time_ms'])
        used=replies.get(v['action'])
        require(v['accepted']=='0' or used==t+1400,'reply')
        with Image.open(file) as img:shots.append(Shot(i,v['action'],t,used,img.copy(),v['image']))
    return shots

def inspect(job):
    require(job in VALID,'unknown job')
    g,s=job.split('/')
    b=bank()
    prop=suggest(b['maps'][s],b['closures'][s])
    require(prop==b['proposals'][s],'changed proposal')
    route=prop['action']
    if route=='REVIEW':
        return dict(job=job,device=False,authorized=False,route=route,reason=prop['why'])
    root=ALT if route=='EAST' else MAIN
    r,votes=one(root,g,s)
    evidence(root,r,votes)
    return dict(**detail(r),job=job,route=route,receipts=votes)

def single(job,mode='unavailable'):
    require(mode in MODES,'invalid mode')
    wanted=inspect(job)
    require(wanted['route']!='REVIEW','blocked')
    change=wanted['route']=='EAST'
    g,s=job.split('/')
    base=ALT if change else MAIN
    spec=plan(g,change)
    require(spec==load(base/g/'设计.json'),'plan')
    index,=(i for i,j in enumerate(spec['jobs']) if j[1]==s)
    with TemporaryDirectory(prefix='s2r-queue-') as dest:
        root=Path(dest)/g
        if g=='后向':
            r,_=one(base,'空场',s)
            safe_copy(base/r['source'],root.parent/r['source'])
        invoke(root,1,change,[s])
        rec,=load(root/'回执.json')
        require(rec==load(base/g/'回执.json')[index],'trajectory differs')
        with patch.object(origin,'EVENTS',EVENTS):
            r,v=rating.assess((root,spec,rec))
        row,votes=stringify(r),list(map(stringify,v))
        require((row,votes)==one(base,g,s),'scores differ')
        shots=evidence(root.parent,row,votes)
        state=check(s,shots,wanted['patrol_ok'],mode,2)
        return dict(record=wanted,review=state,contact=mode,reproduced=True)

def launch(job,mode):
    proc=subprocess.run([sys.executable,'-B','-m','s2r_foresight.agent','run',mode,job],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,check=True,text=True,timeout=600)
    return json.loads(proc.stdout.splitlines()[-1])

def schedule(jobs,mode='unavailable',inspect=inspect,launch=launch):
    require(mode in MODES and 0<len(jobs)<=len(VALID) and len(set(jobs))==len(jobs)
        and set(jobs)<=VALID,'jobs')
    out=dict(state='REVIEW',runs=[],remaining=list(jobs),device=False,authorized=False,
             proposal='scripted',simulated_contact=mode,deployment='REVIEW')
    for job in jobs:
        entry=dict(job=job,passed=False,route='REVIEW',reproduced=False)
        out['runs'].append(entry)
        out['remaining'].pop(0)
        try:
            wanted=inspect(job)
            require(wanted['job']==job and wanted['device'] is False and wanted['authorized'] is False,'simulation')
            entry['route']=wanted['route']
            if entry['route']=='REVIEW':
                entry['reason']=wanted['reason']
                return out
            require(entry['route'] in ('EAST','ORIGINAL'),'route')
            r=launch(job,mode)
            require(r['record']==wanted and r['reproduced'] is True and r['contact']==mode,'replay')
            votes=wanted['receipts']
            ok=(wanted['patrol_ok'] is True and len(votes)==3 and all(
                v['station']==str(i) and v['accepted']=='1' and re.fullmatch('[a-f0-9]{64}',v['image'])
                for i,v in enumerate(votes,1)) and mode=='ok' and r['review']['state']=='EVIDENCE_MATCH'
                and r['review']['signed']==3)
            entry.update(passed=bool(ok),reproduced=True,evidence=r)
        except Exception as exc:
            entry['error']=type(exc).__name__
        if not entry['passed']:return out
    out['state']='COMPLETED'
    return out

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='run':result=single(args[1],args[0])
    elif cmd=='inspect':result=inspect(*args)
    elif cmd=='queue':result=schedule(args)
    elif cmd=='demo':result=schedule(args,'ok')
    elif cmd=='demo-trip':result=schedule(args,'trip')
    else:raise ValueError('invalid action')
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    sys.exit(3 if result.get('state')=='REVIEW' else 0)
