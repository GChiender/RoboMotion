"""Replay one predeclared stress job on the offline physics stack, never a patrol dispatch."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
from . import audit,study
from .study import HERE,require,sha,load,base

EXAMPLES=[('N411','avoid_minusW1500'),('N411','avoid_minusW2000'),('N411','avoid_plusS1080'),
          ('N412','avoid_minusW0'),('N413','avoid_clearW0'),('N414','avoid_plusN2000'),
          ('N417','avoid_plusW0'),('N415','avoid_minusW1000')]
write=base.write


def run(args):
    spec,cfg,model=args
    site,kind=spec
    key=[site,kind,'lookout']
    check=dict(site=site,kind=kind,device=False)
    if site=='N417' and kind=='avoid_plusW0' and not cfg['closures'][site]['legs']:
        return dict(check,status=3,reason='no_route',started=False)
    require(key in cfg['jobs'],'case not on the stress schedule')
    root=Path(tempfile.mkdtemp(prefix='p30w-sentinel-'))
    p=root/'巡检'
    print('诊断复跑',*spec,root,flush=True)
    base.prepare(p,cfg,key)
    rec=study.job((p,model,cfg,*key))
    groups=audit.one(('new',p,cfg,model,key,rec))
    r,=groups[0]
    for name,group in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        if group:audit.save(root,name,group)
    reference=HERE/'巡检'/kind/'lookout'
    require(rec==load(reference/(site+'-run.json')) and r['pose']==sha(reference/(site+'-body.npz'))
           and r['gate_sha']==sha(reference/(site+'-gate.json')),'changed replay')
    check.update(started=True,status=0 if r['accepted'] else 3,reason=r['reason'],trace=r['trace'],
        pose=r['pose'],gate=r['gate_sha'],end_ms=r['end_ms'],signed=r['signed'],gap_mm=r['gap_mm'],
        overlap_ms=r['overlap_ms'],high_ms=r['high_ms'],still=r['all_still'],reserve_ms=r['reserve_ms'])
    write(root/'证据.json',check)
    return check


if __name__=='__main__':
    cfg,model=study.design()
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(8) as pool:items=list(pool.map(run,[(s,cfg,model) for s in EXAMPLES]))
        write(Path(sys.argv[2]),items)
    else:
        result=run((sys.argv[1:],cfg,model))
        print(result)
        raise SystemExit(result['status'])
