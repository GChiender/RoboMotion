"""Reproduce a complete offline route or a pre-simulation denial, never issue commands."""
import sys,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import corrected,score
from .experiment import HERE,ARMS,scenarios,require,run,missions,e,sha
from .score import load,csv_out

SAMPLES=[('N412','avoid','later12'),('N411','avoid','matched'),('N415','avoid','clear'),
         ('N414','broad','matched'),('N418','around','later12'),('N417','avoid','matched'),
         ('N411','front','later6'),('N416','around','later6')]


def select(s,arm,k):
    require(s in run.SITES and arm in ARMS and k in scenarios(arm),'unsupported condition')
    return [s,arm+'_'+k,'lookout']


def replay(spec):
    key=select(*spec)
    s,name,a=key
    cfg,model=corrected.design()
    require(cfg==load(HERE/'复验/设计.json'),'fixture')
    tmp=Path(tempfile.mkdtemp(prefix='p30w-detour-'))
    print('离线复跑',*spec,tmp,flush=True)
    if key in cfg['rejected']:
        item=dict(key=key,offline=True,launched=False,status=3,reason=cfg['closures'][s]['reason'])
        require(item['reason']=='no route','denial')
        print('禁行覆盖后不可达，停止并保留复核。')
    else:
        root=tmp/'复验'
        e.previous.sim.tx.prepare(root/name/a/'mask/alert',cfg['maps'])
        record=corrected.job((root,model,cfg,*key))
        require(record==load(HERE/'复验'/name/a/(s+'-run.json')),'record changed')
        values=score.one((root,cfg,model,key,record))
        for group,rows in zip(('任务','签收','点检','时序'),values,strict=True):
            if rows:csv_out(tmp/(group+'.csv'),rows)
        r,=values[0]
        require(r['gate_sha']==sha(HERE/'复验'/name/a/(s+'-gate.json')),'gate changed')
        item=dict(key=key,offline=True,launched=True,status=0 if r['joint'] else 3,
                  trace=r['trace'],reason=r['reason'],passed=r['joint'],gap=r['gap_mm'],
                  observed_ms=r['high_ms'],enabled_ms=r['overlap_ms'],reset=r['reset_count'])
        print(*spec,r['reason'],'签收',r['signed'],'相交',r['intersect'],'占道许可 ms',r['overlap_ms'],
              '上层授权 ms',r['high_ms'],'闭环通过' if r['joint'] else '待复核',flush=True)
    missions.write(tmp/'验收.json',item)
    return item


if __name__=='__main__':
    if sys.argv[1]=='batch':
        with ProcessPoolExecutor(8) as pool:items=list(pool.map(replay,SAMPLES))
        missions.write(Path(sys.argv[2]),items)
    else:raise SystemExit(replay(sys.argv[1:])['status'])
