"""Retry a previously interrupted simulated patrol, ranked before seeing new results."""
from pathlib import Path
import json,subprocess,argparse
from s2r_sameworld.queue import CONTROLS,approved
from s2r_sameworld.audit import output
from .source import sha,require,PRIOR,PIN,HERE
from .admission import reserve

def plan(horizon):
    if type(horizon)!=int or horizon not in (900000,1200000):raise ValueError('invalid horizon')
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and
        sha(PRIOR/'评估/场景.csv')=='e5e146796e22675650ad16b5da914f1fbd4e50fe8569491e5c1dac72aefd2fd5','wrong matrix')
    candidates=[]
    for r in approved(PRIOR):
        if r['arm']!='normal':continue
        gate=reserve(int(r['first_ms']),horizon)
        pending=r['site'] not in CONTROLS and r['complete']=='1' and r['reason']=='image_deadline' and r['stations']=='6'
        candidates.append(dict(site=r['site'],mode=r['mode'],route=r['route'],control=r['control'],
            pending=int(pending),eligible=int(pending and gate['dispatch']),**gate))
    return sorted(candidates,key=lambda r:(-r['eligible'],-r['forecast_ms'],r['site']))

def choose(horizon,site=None):
    return next((r for r in plan(horizon) if r['eligible'] and (site is None or site==r['site'])),None)

def launch(dest,site=None):
    from .score import episode
    order=choose(1200000,site)
    if not order:print('REVIEW');return 3
    require(dest.is_absolute() and dest.resolve()==dest and not dest.exists() and not dest.is_symlink(),'new local output only')
    dest.mkdir(mode=0o700)
    output(dest/'预算.csv',plan(1200000))
    selected=order['site']
    print(json.dumps(order),flush=True)
    subprocess.run(['bash',str(HERE/'run.sh'),str(dest),'full',selected],check=True)
    groups=episode(dest,'full',selected)
    result=groups[0][0]
    require(order['route']==result['route'] and order['mode']==result['mode'],'changed route')
    passed=result['outcome']=='complete' and result['complete']==2 and result['stations']==6
    receipt=dict(request=order,summary=result,jobs=groups[1],images=groups[4][0],
       hardware=False,simulation=True,online=False,status='COMPLETED' if passed else 'REVIEW',
       code=sha(Path(__file__)),rule=sha(HERE/'排班.md'))
    with (dest/'调度.json').open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2,default=lambda a:a.item())
    print(receipt['status'],selected,result['end_ms'],flush=True)
    return 0 if passed else 3

if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('--out',type=Path)
    c.add_argument('--minutes',type=int,choices=[15,20],default=20)
    c.add_argument('site',nargs='?')
    a=c.parse_args()
    key=choose(a.minutes*60000,a.site)
    if not key:print('REVIEW');raise SystemExit(3)
    if a.out:raise SystemExit(launch(a.out,a.site))
    print(json.dumps(key))
