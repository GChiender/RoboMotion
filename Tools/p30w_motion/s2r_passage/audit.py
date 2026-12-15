"""Verify the original per-tick policy, body, photographs and first divergence from empty runs."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from functools import partial
from s2r_refuge import audit as parent
from . import study,measure
from .study import sha,load,require
save=parent.save


def one(args):
    root,cfg,model,key,rec=args
    site,name,a=key
    c=cfg['conditions'][name][site]
    boxes=cfg['maps'][site]['boxes']
    with patch.object(parent.prior.score,'classic',measure.truth),patch.object(
         measure.blind,'geometry',partial(measure.region,boxes)),patch.object(parent,'measure',measure.additional),patch.object(
         parent,'sensor',measure.receipt),patch.object(parent.rays,'verify',measure.pixels):
        groups=parent.one(('new',*args))
    r,=groups[0]
    require(parent.photos(r,groups[2]),'unsigned')
    require(not r['truncated'] and r['world_valid'] and r['primary_steps']==r['end_ms']//20,'horizon')
    require(r['first_ms']==r['release_ms']==3000 and r['overlap_ms']<=r['high_ms'],'permit')
    r.update(speed=c['speed'],wide=int(c['wide']),side=c['side'],slot=c['slot'],reference=c['reference'],
        route='wide' if c['wide'] else r['branch'],sensor='wide' if c['wide'] else 'native')
    return groups


def jobs(root,partial_run=False):
    cfg,model=study.design()
    require(load(root/'设计.json')==cfg,'frozen inputs')
    if not partial_run:
        return [(root,cfg,model,k,r) for k,r in zip(cfg['jobs'],load(root/'回执.json'),strict=True)]
    todo=[]
    for key in cfg['jobs']:
        s,n,a=key
        if (root/n/a/(s+'-gate.json')).is_file() and (root/(n.split('_')[0]+'_clear')/a/(s+'-gate.json')).is_file():
            todo.append((root,cfg,model,key,load(root/n/a/(s+'-run.json'))))
    return todo


def score(root,out,n):
    todo=jobs(root)
    out.mkdir()
    with ProcessPoolExecutor(n) as pool:
        values=list(pool.map(one,todo))
    groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
    rows=groups[0]
    require(len(rows)==400 and sum(r['episodes'] for r in rows)==len(groups[4]),'scope')
    for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        save(out,name,rows)
        print(name,len(rows),flush=True)


if __name__=='__main__':
    if len(sys.argv)>2:score(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
    else:
        run=jobs(Path(sys.argv[1]),True)
        print(len(run))
        for arg in run[:16]:
            r=one(arg)[0][0]
            print(r['site'],r['kind'],r['entry_ms'],r['deny_ms'],r['stable_margin_ms'],r['reason'],r['usable'],r['masked_range'],r['lost_frames'])
