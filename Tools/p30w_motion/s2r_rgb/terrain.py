"""Surface sensitivity. Local MuJoCo instances only. No changes to frozen baseline code."""
import csv,json,sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import physical as p,verify
from .inputs import sha,require,write,jsonl

LEVELS=(.2,.4,.7,1.)
CASE='person_fast'


def surface(w,mu):
    m=w.model
    require(mu in LEVELS and m.npair==0 and m.geom(0).name=='floor','unknown model or level')
    ids=[m.geom(k+'_foot_0').id for k in ('FL','RL','FR','RR')]
    require(m.geom_friction[0,0]==.5 and (m.geom_friction[ids,0]==.7).all(),'changed baseline')
    if mu!=.70:
        # Same priorities. Raise floor or lower both materials so the combined value is mu.
        m.geom_friction[0,0]=mu
        m.geom_friction[ids,0]=min(mu,.7)
    return ids


def validate_contact(w,mu,ids):
    seen=set()
    for c in w.data.contact:
        a,b=sorted(map(int,c.geom))
        if a!=0:continue
        require(b in ids,'non-wheel floor contact')
        require(c.dim==3 and np.all(c.friction[:2]==mu),'effective friction')
        seen.add(b)
    return seen


def job(arg):
    scene,mu,clip,base,dest=arg
    out=dest/f'mu_{round(mu*100):03d}'
    key=scene['id']+'_'+CASE
    original=p.body.install
    advance=p.integrate
    ids=[];seen=set();count=0
    def create(s):
        w,xml=original(s)
        ids.extend(surface(w,mu))
        return w,xml
    def step(w,cmd):
        nonlocal count
        result=advance(w,cmd)
        touched=validate_contact(w,mu,ids)
        count+=len(touched)
        seen.update(touched)
        return result
    result=dict(id=scene['id'],mu=mu,passed=False,reason='incomplete')
    # Each worker has private module bindings. No side effects in a later trial.
    try:
        with patch.object(p.body,'install',create),patch.object(p,'integrate',step):
            r=p.trial((scene,CASE,clip,out))
        require(seen==set(ids) and len(ids)==4,'missing wheel')
        require(r['trigger_ms']==6140 and r['trigger_reason']=='uncertain','event')
        if mu==.7:
            require((out/(key+'.json')).read_bytes()==(base/(key+'.json')).read_bytes(),'reference mismatch')
            with np.load(out/(key+'.npz')) as a,np.load(base/(key+'.npz')) as b:
                for k in a.files:np.testing.assert_array_equal(a[k],b[k])
        require(all(x['batch']==clip[0]['batch']+i for i,x in enumerate(clip)),'clock hole')
        info=verify.inspect(out,[None]*clip[0]['batch']+clip,r)
        result.update(**info,trigger_speed_mps=r['trigger_speed_mps'],confirmed_ms=r['confirmed_ms'],
                      passed=bool(r['brake_passed']),reason='ok' if r['brake_passed'] else 'brake')
    except (ValueError,RuntimeError) as exc:
        result['reason']=str(exc)
    result.update(wheels=len(seen),wheel_tick_contacts=count)
    return result


def run(root,dest,only):
    layouts=[s for s in p.scenes()+p.extra() if not only or s['id'] in only]
    require(len(layouts)==(len(only) if only else 36),'scene count')
    dest.mkdir()
    for mu in LEVELS:(dest/f'mu_{round(mu*100):03d}').mkdir()
    base=root/'实录驱动停车'
    clip=p.window(root,CASE)
    write(dest/'plan.json',dict(levels=LEVELS,case=CASE,layouts=[s['id'] for s in layouts],
        sha={f.name:sha(f) for f in map(Path,[__file__,p.__file__,verify.__file__,base/'plan.json',
                                              root/'时序_old/timeline.jsonl'])}))
    with ProcessPoolExecutor(max_workers=min(12,len(layouts)*4)) as pool:
        rows=list(pool.map(job,[(s,mu,clip,base,dest) for s in layouts for mu in LEVELS]))
    with (dest/'停步.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for mu in LEVELS:
        sel=[r for r in rows if r['mu']==mu]
        ok=[r for r in sel if r['passed']]
        summary[str(mu)]=dict(n=len(sel),passed=len(ok),failed={r['id']:r['reason'] for r in sel if not r['passed']},
           ranges={k:[min(r[k] for r in ok),max(r[k] for r in ok)] for k in
               ('from_request_m','from_frame_m','trigger_speed_mps','sustained_ms','nonzero_after') if ok})
        print(mu,len(ok),summary[str(mu)]['ranges'])
    write(dest/'summary.json',summary)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
