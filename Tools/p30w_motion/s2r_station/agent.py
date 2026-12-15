"""Scripted proposals. A fresh offline physics process per item. No robot transport."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,json
from s2r_crossing.grade import read
from . import contact as c
from .contact import HERE,ROOT,MODES,EVENTS,SITES,G,sha
from .evidence import matrix,check_stop,ROUTES,bank,plan,require
from .proof import PINS

def pinned(path):
    require(path.resolve()==path and sha(path)==PINS[path.relative_to(HERE).as_posix()],'unverified source')
    return path

def table(name):
    return read(pinned(HERE/'复核'/(name+'.csv')))

def fleet():
    maps=table('地图');status=table('检查')
    trials=table('逐项签收')
    require([x['site'] for x in maps]==list(bank()['maps']),'invalid roster')
    items=[]
    for row in maps:
        s=row['site']
        a=[v for v in status if v['site']==s]
        require(len(a)==2 and {v['variant'] for v in a}==set(ROUTES),'pair')
        items.append(dict(site=s,label=row['label'],approaches=a,contact_demo=s in SITES,
            observations=[v for v in trials if v['site']==s]))
    return dict(device=False,authorized=False,proposal='scripted',real_contacts=0,deployment='REVIEW',
        default_route=ROUTES[0],modes=list(MODES),scenarios=list(EVENTS),maps=items)

def inspect(site):
    for job in fleet()['maps']:
        if job['site']==site:return job
    raise ValueError('unknown site')

def valid(mode,event,jobs):
    if not (mode in MODES and event in EVENTS and 1<=len(jobs)<=len(SITES) and
        all(j in SITES for j in jobs) and len(set(jobs))==len(jobs)):
        raise ValueError('choose hybrid or gpt, a simulation case and distinct K601/K614')

def reference(dest):
    pinned(dest/'核验'/(G+'.json'))

def audit():
    for rel in PINS:pinned(HERE/rel)
    for key in ROUTES:matrix(HERE/key,plan(key))
    for e in EVENTS:
        for m in MODES:
            dest=ROOT/e/m
            for s,one in matrix(dest,c.spec(m,e)).items():check_stop(dest,s,one,e,m)

def single(mode,event,site):
    valid(mode,event,[site])
    src=ROOT/event/mode
    reference(src)
    expected=matrix(src,c.spec(mode,event))[site]
    ref=check_stop(src,site,expected,event,mode)
    with TemporaryDirectory(prefix='station-run-') as work:
        dest=Path(work)
        c.simulate(dest,mode,event,(site,))
        c.score(dest,dest/'核验',mode,event,(site,))
        result=matrix(dest,c.spec(mode,event,(site,)))[site]
        review=check_stop(dest,site,result,event,mode)
        require(all(result[i]==expected[i] for i in (0,1,4)) and review==ref,'non-reproducible')
        return dict(**review[0],device=False,reproduced=True,checks=review[1])

def launch(mode,event,site):
    p=subprocess.run([sys.executable,'-B','-m','s2r_station.agent','run',mode,event,site],
        stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,check=True,text=True,timeout=600)
    return json.loads(p.stdout.splitlines()[-1])

def schedule(mode,jobs,event='absent'):
    valid(mode,event,jobs)
    out=dict(state='REVIEW',device=False,authorized=False,simulation=True,proposal='scripted',
        provider=mode,event=event,planned=jobs,results=[])
    for s in jobs:
        try:
            item=launch(mode,event,s)
            good=(event=='ok' and item['site']==s and item['provider']==mode and item['event']==event
              and item['device'] is False and item['reproduced'] is True and item['completed']==item['passed']==1
              and item['observed']==3 and item['withheld']==item['stopped']==item['alarm_signed']==0)
            out['results'].append(item)
        except Exception as err:
            out['results'].append(dict(site=s,error=type(err).__name__))
            return out
        if not good:return out
    out['state']='COMPLETED'
    return out

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='run':result=single(*args)
    elif cmd=='inspect':result=inspect(*args)
    elif cmd=='fleet':result=fleet()
    elif cmd=='queue':result=schedule(args[0],args[1:])
    elif cmd=='demo':result=schedule(args[0],args[2:],args[1])
    else:raise ValueError('action')
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    sys.exit(3 if result.get('state')=='REVIEW' else 0)
