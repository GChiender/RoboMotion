"""Offline reproduction of one scheduled case or preflight refusal, without a device backend."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
from . import audit,study
from .verdict import reasons
from .study import HERE,require,sha,write,load,CONFIG,run,ex

EXAMPLES=[('N411','shift','avoid_matched'),('N414','turn','around_later6'),('N415','both','avoid_clear'),
          ('N418','both','avoid_later12'),('N412','both','around_later12'),('N417','both','avoid_matched'),
          ('N413','both','avoid_plus'),('N416','both','avoid_minus')]


def select(site,mode,kind):
    valid={a+'_'+k for a in ex.BYPASS for k in ex.scenarios(a)}
    if mode=='both':valid.update(('avoid_plus','avoid_minus'))
    require(site in run.SITES and mode in CONFIG and kind in valid,'unknown case')
    return [site,kind,'lookout']


def simulate(job):
    spec,configs,model=job
    key=select(*spec)
    site,mode,kind=spec
    cfg=configs[mode]
    root=Path(tempfile.mkdtemp(prefix='p30w-route-'))
    dest=root/'路线'/mode
    dest.parent.mkdir()
    print('离线复验',*spec,root,flush=True)
    item=dict(site=site,layout=mode,kind=kind,device=False)
    if key in cfg['rejected']:
        item.update(reason=cfg['closures'][site]['reason'],started=False,status=3)
    else:
        study.prepare(dest,cfg,key)
        rec=study.job((dest,model,cfg,*key))
        groups=audit.one((mode,dest,cfg,model,key,rec))
        row,=groups[0]
        for name,group in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
            if group:audit.save(root,name,group)
        item.update(started=True,status=0 if row['passed'] else 3,reason='|'.join(reasons(row)) or 'none',
            trace=row['trace'],pose=row['pose'],gate=row['gate_sha'],record=rec['record'],end=row['end_ms'],
            signed=row['signed'],gap=row['gap_mm'],overlap=row['overlap_ms'],graph=row['high_ms'],steps=row['steps'])
    print(*spec,'离线通过' if item['status']==0 else '复核',item['reason'],flush=True)
    write(root/'证据.json',item)
    return item


def verify(items):
    require(len(items)==len({(x['site'],x['layout'],x['kind']) for x in items}),'duplicate')
    for r in items:
        mode,site,name=r['layout'],r['site'],r['kind']
        ref=HERE/'路线'/mode
        cfg=load(ref/'设计.json')
        key=select(site,mode,name)
        if not r['started']:
            require(key in cfg['rejected'] and cfg['closures'][site]['reason']==r['reason'] and r['status']==3,'changed refusal')
            continue
        p=ref/name/'lookout'
        record=load(p/(site+'-run.json'))
        require(key in cfg['jobs'] and r['record']==record['record'] and r['pose']==record['pose']==sha(p/(site+'-body.npz'))
                and r['gate']==sha(p/(site+'-gate.json')),'changed recording')


if __name__=='__main__':
    configs,model=study.design()
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(8) as pool:items=list(pool.map(simulate,[(s,configs,model) for s in EXAMPLES]))
        verify(items)
        write(Path(sys.argv[2]),items)
    else:
        v=simulate((sys.argv[1:],configs,model))
        verify([v])
        raise SystemExit(v['status'])
