"""Rerun a selected archived blind-entry task with a fresh model, graph and output."""
from pathlib import Path
import tempfile,sys
from concurrent.futures import ProcessPoolExecutor
from . import runs,extension,compare,audit
from .runs import require,HERE,write,e,run
from .audit import csv_out
MODES={'entry':'巡检','bay':'候位','new':'新时刻'}
EXAMPLES=[('entry','N415','early','lookout'),('entry','N418','slit','lookout'),
    ('entry','N416','after','sector'),('entry','N416','wall','lookout'),
    ('entry','N411','after','lookout'),('entry','N413','late','sector'),
    ('bay','N415','early','lookout'),('bay','N418','early','lookout'),
    ('bay','N412','after','sector'),('bay','N413','jitter','lookout'),
    ('new','N416','open','sector'),('new','N417','jitter','lookout')]
def casekey(case):
    mode,s,k,a=case
    if mode not in MODES or s not in run.SITES or a not in runs.world.ARMS:raise ValueError('unknown')
    valid=runs.world.CASES if mode=='entry' else extension.cases(mode=='bay')
    if k not in valid:raise ValueError('condition')
    return MODES[mode],[s,k,a]

def once(case):
    group,key=casekey(case)
    s,k,a=key
    folder=HERE/group
    cfg,model=runs.design() if group=='巡检' else extension.design(group=='候位')
    require(e.receipts.read(folder/'设计.json')==cfg,'archived plan')
    out=Path(tempfile.mkdtemp(prefix='p30-blind-'))
    print('离线仿真',*case,out,flush=True)
    e.previous.sim.tx.prepare(out/k/a/'mask/alert',cfg['maps'])
    rec=(runs.job if group=='巡检' else extension.job)((out,model,cfg,*key))
    expected=e.receipts.read(folder/k/a/(s+'-run.json'))
    require(rec==expected,'trajectory or receipt mismatch')
    rows=audit.one((out,cfg,model,key,rec))
    r,=rows[0]
    r['source']=str(group+'/'+r['source'].split('/',1)[1])
    for name,block in zip(('任务','回执','点检','时序'),rows,strict=True):
        if block:
            csv_out(out/(name+'.csv'),[dict(row,batch=group) for row in block])
    status=0 if r['before_entry'] else 3
    result=dict(offline=True,match=True,case=case,exit_status=status,proof=rec,row=run.read(out/'任务.csv')[0])
    write(out/'验收.json',result)
    print(*case,'签收',r['signed'],'许可重叠 ms',r['overlap_ms'],'最小间隙 mm',r['gap_mm'],
           '提前停稳检查通过' if not status else '待复核',flush=True)
    return result

if __name__=='__main__':
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(7) as pool:rows=list(pool.map(once,EXAMPLES))
        write(Path(sys.argv[2]),rows)
    else:raise SystemExit(once(tuple(sys.argv[1:]))['exit_status'])
