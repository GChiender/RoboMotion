"""Matched, four-level contact stress test on one complete route per layout family."""
import csv,gzip,json,sys,shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_cycle import rooms
from . import terrain
from .inputs import require,sha,write,lines

def jobs():
    scenes=rooms.extra()
    require(len(scenes)==len({s['family'] for s in scenes})==6,'families')
    return [(s,mu) for s in scenes for mu in terrain.LEVELS]


def check(r):
    return bool(r['passed'] and r['complete'] and r['collision'] is None
        and r['trip_ms'] is None and r['min_person_gap_m']>0 and r['checks']==3
        and r['accepted']==r['receipts']==r['actions'] and r['stop_ms']<=2200
        and r['resume_after_clear_ms']>=2000 and r['max_position']<=.08 and r['max_angle']<=5)


def once(args):
    s,mu,stage,ref=args
    sid=s['id']
    folder=stage/f'mu_{round(mu*100):03d}'
    c=rooms.coupled
    ids=[];seen=set()
    faults=[]
    install=c.install
    def build(scene):
        w,xml=install(scene)
        ids.extend(terrain.surface(w,mu))
        return w,xml
    def advance(w,cmd):
        mit,hit=rooms.integrate(w,cmd)
        try:seen.update(terrain.validate_contact(w,mu,ids))
        except ValueError as exc:
            if not faults:faults.append(str(exc))
        return mit,hit
    with patch.object(c,'install',build),patch.object(c,'step',advance):
        r=c.trial((s,folder,True,'approach'))
    if mu==.7 and ref is not None:
        require(r==json.loads((ref/(sid+'.json')).read_text()),'summary mismatch')
        with np.load(folder/(sid+'.npz')) as a,np.load(ref/(sid+'.npz')) as b:
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    return dict(family=s['family'],name=s['name'],mu=mu,wheels=len(seen),
          contact_issue=' '.join(faults),validated=check(r) and len(seen)==4 and not faults,
          **{k:v for k,v in r.items() if k not in ('images','refused')})


def run(base,ref,stage):
    stage.mkdir()
    frozen=base/'验收证据/frozen.sha256'
    for entry in frozen.read_text().splitlines():
        digest,name=entry.split(maxsplit=1)
        require(sha(Path(name))==digest,'unfrozen controller')
    require(sha(frozen)==json.loads((ref/'controller.json').read_text())['frozen_sha256'],'reference')
    for mu in terrain.LEVELS:(stage/f'mu_{round(mu*100):03d}').mkdir()
    work=jobs()
    write(stage/'plan.json',dict(surface=list(terrain.LEVELS),jobs=[(s['id'],mu) for s,mu in work],
        inputs={p.name:sha(p) for p in [frozen,ref/'controller.json',Path(rooms.__file__),
             Path(terrain.__file__),Path(__file__)]}))
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows=list(pool.map(once,[(s,mu,stage,ref) for s,mu in work]))
    write(stage/'summary.json',rows)
    print('validated',sum(int(r['validated']) for r in rows),len(rows))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
