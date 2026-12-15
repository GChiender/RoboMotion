"""Run one isolated synthetic patrol, with no remote paths or control transports."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile,sys
from . import run,near,transfer,evaluate
from .run import e,HERE,require,write,read
from s2r_mission.branch import csv_out
EXAMPLES=(('N411','sudden','prior','sr9'),('N413','lead','slow','sr9'),
          ('N416','sudden','wide','m57'),('N414','lead','slow','a54'),
          ('N415','near','prior','sr9'),('N415','near','sector','sr9'),
          ('N418','fringe','sector','sr9'),('N416','empty','sector','sr9'))

def spec(s,k,a,model):
    if s not in run.SITES or model not in ('sr9','m57','a54'):raise ValueError('scenario')
    if model!='sr9':
        module=transfer
        folder=HERE/'轮地'/model
        v=model
    elif k=='near' or a=='sector':
        module=near
        folder=HERE/'近距'
        v='extra'
    else:
        module=run
        folder=HERE/'全程'
        v='sr9'
    cfg,policy=module.design()
    require([s,k,a] in cfg['jobs'] and cfg==e.receipts.read(folder/'设计.json'),'not tested')
    return module,folder,v,cfg,policy

def once(case):
    s,k,a,model=case
    module,folder,v,cfg,policy=spec(*case)
    out=Path(tempfile.mkdtemp(prefix='p30-impact-'))
    print('离线仿真',*case,out,flush=True)
    e.previous.sim.tx.prepare(out/k/a/'mask/alert',cfg['maps'])
    args=(out,policy,cfg,s,k,a)
    rec=module.job(args+(model,) if module==transfer else args)
    expected=e.receipts.read(folder/'回执.json')[cfg['jobs'].index([s,k,a])]
    require(rec==expected,'trajectory or receipt mismatch')
    rows=evaluate.one((out,cfg,policy,s,k,a,v))
    for name,group in zip(('任务','回执','点检','时序'),rows,strict=True):
        f=out/(name+'.csv')
        if group:csv_out(f,group)
        if (HERE/'核验').exists():
            actual=[r for r in read(HERE/'核验'/f.name) if (r['site'],r['kind'],r['arm'],r['version'])==(s,k,a,v)]
            require(actual==(read(f) if group else []),'score mismatch')
    row=rows[0][0]
    status=0 if row['clean'] else 3
    result=dict(offline=True,match=True,case=case,exit_status=status,proof=rec,row=read(out/'任务.csv')[0])
    write(out/'验收.json',result)
    print(*case,'签收',row['signed'],'许可重叠 ms',row['overlap_ms'],'最小间隙 mm',row['gap_mm'],
        '通过' if not status else '待复核',flush=True)
    return result

if __name__=='__main__':
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(8) as pool:rows=list(pool.map(once,EXAMPLES))
        write(Path(sys.argv[2]),rows)
    else:raise SystemExit(once(tuple(sys.argv[1:]))['exit_status'])
