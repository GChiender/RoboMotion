"""One complete simulation, in a new directory, with all stored receipts checked."""
from pathlib import Path
import sys,tempfile
from concurrent.futures import ProcessPoolExecutor
from s2r_mission.branch import read,csv_out
from . import missions as tasks, evaluate
from .missions import run,e,require,HERE,OLD,sha,write
from .order import OrderedGate
from .verdict import classify
from unittest.mock import patch

SAMPLE=(('N411','open'),('N411','after'),('N418','early'),('N416','jitter'),
        ('N415','clear'),('N412','wall'),('N413','late'),('N414','reopen'),
        ('N417','delayed'),('N418','open'),('N414','reopen','base'),('N415','early','base'))


def key(site,kind,mode='watch'):
    if site not in run.SITES or kind not in tasks.FAMILIAR+tasks.EXTRA or mode not in ('watch','base'):
        raise ValueError('expected site N411–N418, a listed condition and watch/base')
    if mode=='base':return 'prior' if kind in tasks.FAMILIAR else 'control'
    return mode


def once(case):
    arm=key(*case)
    s,k=case[:2]
    group='候位' if arm=='prior' else arm
    job=[s,k,'lookout']
    cfg,model=tasks.extension.design(True) if arm=='prior' else tasks.design(arm)
    root=OLD/group if arm=='prior' else HERE/group
    require(e.receipts.read(root/'设计.json')==cfg and job in cfg['jobs'],'scenario')
    tmp=Path(tempfile.mkdtemp(prefix='p30w-observe-'))
    print('仅离线',s,k,arm,tmp,flush=True)
    out=tmp/group
    e.previous.sim.tx.prepare(out/k/'lookout/mask/alert',cfg['maps'])
    fn=tasks.extension.job if arm=='prior' else tasks.job
    with patch.object(tasks.stage,'Gate',OrderedGate):rec=fn((out,model,cfg,*job))
    expect=e.receipts.read(root/k/'lookout'/(s+'-run.json'))
    require(rec==expect,'trajectory, image or receipt changed')
    if arm=='watch':
        gate=Path(k)/'lookout'/(s+'-gate.json')
        require(sha(out/gate)==sha(root/gate),'timing change')
    result=evaluate.one((out,cfg,model,job,rec,arm))
    r,=result[0]
    for name,rows in zip(('任务','签收','点检','时序'),result,strict=True):
        if rows:csv_out(tmp/(name+'.csv'),rows)
    reference,=[v for v in read(HERE/'核验/任务.csv') if v['branch']==arm and v['site']==s and v['kind']==k]
    row=read(tmp/'任务.csv')[0]
    require(all(reference[col]==row.get(col,'') for col in reference),'evidence mismatch')
    status=3 if classify(r) else 0
    item=dict(case=case,branch=arm,match=True,status=status,offline=True,row=reference)
    write(tmp/'验收.json',item)
    print('离线',s,k,arm,r['reason'],'签收',r['signed'],'首次执行许可 ms',r['first_ms'],
          '占道上层授权 ms',r['high_ms'],'占道执行许可 ms',r['overlap_ms'],
          '通过' if not status else '待复核',flush=True)
    return item


if __name__=='__main__':
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(12) as pool:rows=list(pool.map(once,SAMPLE))
        write(Path(sys.argv[2]),rows)
    else:raise SystemExit(once(sys.argv[1:])['status'])
