"""Repeat one isolated closed-loop simulation and check it against both raw receipts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from . import audit,study
from .study import previous,require,sha,load,write,HERE,planner


SAMPLE=[('R501','direct_plus'),('R501','avoid_plus'),('R502','avoid_minus'),('R502','avoid_left'),
        ('R516','avoid_clear'),('R517','avoid_plus'),('R519','direct_plus'),('R528','direct_clear')]


def simulate(args):
    cfg,model,site,k=args
    key=[site,k,'lookout']
    if key not in cfg['jobs']:
        denial=next((r for r in cfg['rejected'] if r['site']==site and r['kind']==k),None)
        require(denial is not None,'no such diagnostic')
        return dict(**denial,device=False,started=False,code=3)
    blank=k.split('_')[0]+'_clear'
    ref=HERE/'巡检'
    with TemporaryDirectory(prefix='refuge-diagnostic-') as folder:
        p=Path(folder)/'巡检'
        tasks=[key] if blank==k else [[site,blank,'lookout'],key]
        p.mkdir()
        for item in tasks:
            name=item[1]
            previous.ex.e.previous.sim.tx.prepare(p/name/'lookout/mask/alert',cfg['maps'])
            rec=previous.job((p,model,cfg,*item))
            root=ref/name/'lookout'
            require(rec==load(root/(site+'-run.json')) and sha(p/name/'lookout'/(site+'-gate.json'))==
                    sha(root/(site+'-gate.json')) and sha(root/(site+'-body.npz'))==rec['pose'],'physical receipt')
        row,=audit.one(('new',p,cfg,model,key,rec))[0]
        require(sha(HERE/row['source'])==row['trace'],'recording')
        return dict(site=site,kind=k,device=False,started=True,code=0 if row['usable'] else 3,
                    **{field:row[field] for field in ('reason','trace','pose','gate_sha','signed','steps',
                    'gap_mm','high_ms','overlap_ms','result','all_still','usable')})


if __name__=='__main__':
    cfg,model=study.design()
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(8) as pool:v=list(pool.map(simulate,[(cfg,model,*i) for i in SAMPLE]))
        write(Path(sys.argv[2]),v)
    else:
        item=simulate((cfg,model,*sys.argv[1:]))
        print(item)
        raise SystemExit(item['code'])
