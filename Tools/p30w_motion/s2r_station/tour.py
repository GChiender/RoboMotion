"""Verify a simulated normal contact in the original navigation branch of each map."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
import subprocess,sys,json
from . import run,contact as c,agent
from .rooms import write
from .evidence import HERE,G,ROUTES,plan,require,load,sha,check_stop,matrix

IDS=tuple('K'+str(i) for i in range(601,633))
BASE=HERE/ROUTES[0]

def valid(jobs):
    if not jobs or not set(jobs)<=set(IDS) or len(set(jobs))!=len(jobs):
        raise ValueError('choose distinct K601 through K632')

def design(site):
    valid([site])
    agent.reference(BASE)
    meta=load(BASE/'核验/单穿.json')
    source=BASE/'核验/单穿.csv'
    receipt=BASE/G/'回执.json'
    require(sha(source)==meta['files'][source.name] and sha(receipt)==meta['receipt'],'baseline')
    from s2r_crossing.grade import read
    baseline,=(r for r in read(source) if r['site']==site)
    expected,=(v for v in load(receipt) if v['episode'][1]==site)
    mode=baseline['provider']
    require(mode in c.MODES and baseline['qualified']=='1','invalid baseline')
    spec=plan(ROUTES[0])
    spec['jobs']=[j for j in spec['jobs'] if j[1]==site]
    spec['station']=dict(mode=mode,event='ok',offline=True,sources={p.name:sha(p)
        for p in (Path(__file__),Path(c.__file__),Path(c.gate.__file__),HERE/'全图验证.md')})
    return spec,mode,baseline,expected

def single(site):
    spec,mode,r,entry=design(site)
    with TemporaryDirectory(prefix='tour-') as work:
        d=Path(work)
        run.invoke(d/G,1,spec,partial(c.worker,mode=mode,event='ok'))
        run.assess(d/G,d/'核验',1,spec)
        item=matrix(d,spec)[site]
        decision,checks=check_stop(d,site,item,'ok',mode)
        require(item[0]==r and item[4]==dict(entry,contact=decision['digest']),'changed dynamics')
        require(decision['passed']==1 and decision['observed']==3 and
                all(x['packets']==2 and x['approved']==1 for x in checks),'incomplete contacts')
        return dict(decision,device=False,authorized=False,reproduced=True,reference=r['source'],rgb=r['rgb'],
            review=r['log'],config=spec['station'],checks=checks,contact=load(item[-1]/(site+'-contact.json')))

def launch(site):
    p=subprocess.run([sys.executable,'-B','-m','s2r_station.tour','one',site],text=True,
       check=True,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,timeout=900)
    return json.loads(p.stdout.splitlines()[-1])

def serial(jobs):
    valid(jobs)
    report=dict(device=False,authorized=False,proposal='scripted',planned=jobs,simulation=True,
        event='ok',state='REVIEW',results=[])
    for site in jobs:
        try:
            row=launch(site)
            report['results'].append(row)
            if not(row['site']==site and row['passed']==1 and row['reproduced'] is True and
                row['device'] is False and row['authorized'] is False and row['observed']==3
                and row['stopped']==row['alarm_signed']==row['withheld']==0 and row['completed']==1):return report
        except Exception as exc:
            report['error']=type(exc).__name__
            return report
    report['state']='COMPLETED'
    return report

def batch(out,n):
    require(1<=n<=16,'workers')
    out.mkdir(exist_ok=True)
    def one(site):
        dest=out/(site+'.json')
        if not dest.exists():write(dest,launch(site))
        row=load(dest)
        require(row['site']==site and row['passed']==1 and row['reproduced'] is True,'failed job')
        print(site,row['provider'],row['observed'],flush=True)
    with ThreadPoolExecutor(n) as pool:list(pool.map(one,IDS))

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='batch':batch(Path(args[0]),int(args[1]))
    elif cmd=='one':print(json.dumps(single(*args),ensure_ascii=False,allow_nan=False))
    elif cmd=='demo-route':
        result=serial(args)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        sys.exit(3 if result['state']=='REVIEW' else 0)
    else:raise ValueError('invalid simulation')
