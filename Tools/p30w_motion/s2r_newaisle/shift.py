"""Exclusive, append-only offline shift. Stop on review or an unacknowledged launch."""
import argparse, fcntl, hashlib, json, os, sys
from pathlib import Path
from . import agent
from .design import HERE,IDS,sha,load,BANK
from .pin import DIGEST

PIN='bf825c76a32e53cf85b985d2714f6104d95f308b90d0e28c87a89c17a31c7c77'
MODES=('replay-queue','dispatch')

def check(ok,reason):
    if not ok:raise ValueError(reason)

def wire(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'

def reference():
    """Anchor the exact frozen verdicts independently of the shift journal."""
    docs={s:(HERE/'三组重评'/(s+'.json')).read_bytes() for s in IDS}
    digest=''.join(hashlib.sha256(v).hexdigest() for v in docs.values())
    check(hashlib.sha256(digest.encode()).hexdigest()==PIN and sha(BANK)==DIGEST,'frozen data changed')
    out={m:{} for m in MODES}
    for site,blob in docs.items():
        entry=json.loads(blob)
        check(entry['site']==site,'wrong map')
        for mode in MODES:
            out[mode][site]=agent.dispatch(mode,[site],lambda s:entry['evidence'][1])
    return out

def plan(sites,mode):
    check(isinstance(sites,list) and sites and set(sites)<=set(IDS)
          and len(sites)==len(set(sites)) and mode in MODES,'invalid itinerary')
    code={p.name:sha(p) for p in (Path(__file__),Path(agent.__file__),
          Path(agent.__file__).with_name('closure.py'),Path(agent.__file__).with_name('assess.py'),
          Path(sys.modules[agent.queue.__module__].__file__))}
    return dict(sites=sites,method=mode,device=False,service=False,code=code,bank=DIGEST,
                evidence=PIN,arms=list(agent.ARMS),model=agent.DYNAMIC)

def append(folder,fd,name,doc):
    with (folder/name).open('x',encoding='utf8') as f:
        f.write(wire(doc))
        f.flush()
        os.fsync(f.fileno())
    os.fsync(fd)

def execute(folder,action,*,sites=None,fresh=False,count=None):
    check(action in ('start','resume','status'),'bad action')
    check(count is None or type(count)==int and count>0 and action!='status','bad count')
    check(folder.absolute()==folder.resolve(),'use a direct local path')
    sources=reference()
    if action=='start':
        spec=plan(list(IDS) if sites is None else sites,MODES[int(fresh)])
        folder.mkdir(mode=0o700)
    else:check(sites is None and not fresh,'plan is immutable')
    fd=os.open(folder,os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=='start':append(folder,fd,'plan.json',spec)
        check(all(f.is_file() and not f.is_symlink() for f in folder.iterdir()),'unexpected entry')
        header=load(folder/'plan.json')
        sites,mode=header['sites'],header['method']
        check(wire(header)==wire(plan(sites,mode)),'plan changed')
        chain=sha(folder/'plan.json')
        files={p.name for p in folder.iterdir()}-{'plan.json'}
        completed=[]
        blocked=reason=None
        used=0
        for n,site in enumerate(sites,1):
            begin,end=f'{n:03d}-start.json',f'{n:03d}-end.json'
            ticket=dict(previous=chain,site=site,number=n,method=mode)
            expected=sources[mode][site]
            if begin in files:
                files.remove(begin)
                check((folder/begin).read_text()==wire(ticket),'invalid start record')
                if end not in files:
                    blocked,reason=site,'UNCONFIRMED'
                    break
                files.remove(end)
            else:
                check(not files,'unexpected or out of order records')
                if action=='status' or used==count:break
                append(folder,fd,begin,ticket)
                used+=1
                try:
                    actual=agent.run(mode,[site])
                    record=dict(report=actual) if wire(actual)==wire(expected) else dict(error='UNVERIFIED_RECEIPT')
                except Exception as exc:
                    record=dict(error=type(exc).__name__)
                append(folder,fd,end,dict(start=sha(folder/begin),**record))
            receipt=load(folder/end)
            check(receipt['start']==sha(folder/begin),'different start')
            if 'error' in receipt:
                blocked,reason=site,receipt['error']
                break
            check(wire(receipt)==wire(dict(start=sha(folder/begin),report=expected)),'unverified record')
            if expected['state']!='COMPLETED':
                blocked,reason=site,'REVIEW'
                break
            completed.append(site)
            chain=sha(folder/end)
        check(not files,'remaining evidence after stop')
        tail=sites[len(completed)+int(blocked is not None):]
        state='REVIEW' if blocked else 'PAUSED' if tail else 'COMPLETED'
        return dict(state=state,method=mode,device=False,service=False,completed=completed,
                    blocked=blocked,reason=reason,pending=tail,launched_now=used,plan=sha(folder/'plan.json'))
    finally:os.close(fd)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Local simulation only. Fresh means MuJoCo.')
    cli.add_argument('action',choices=('start','resume','status'))
    cli.add_argument('folder',type=Path)
    cli.add_argument('--count',type=int)
    cli.add_argument('--sites',nargs='+')
    cli.add_argument('--fresh',action='store_true')
    try:r=execute(**vars(cli.parse_args()))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        r=dict(state='REVIEW',reason=type(exc).__name__,device=False,service=False)
    print(json.dumps(r,ensure_ascii=False,indent=2))
    sys.exit(dict(COMPLETED=0,PAUSED=4,REVIEW=3)[r['state']])
