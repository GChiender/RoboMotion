"""Reproduce one task from the frozen set. A status of three means review."""
from pathlib import Path
import argparse,tempfile
from . import audit, run, rooms
from s2r_dispatch.collate import read
from s2r_rgb.inputs import write,require

def simulate(site,arm):
    t=rooms.TEST
    cfg,model=run.plan(t/'地图')
    require([site,arm] in cfg['jobs'],'not a frozen mission')
    tmp=Path(tempfile.mkdtemp(prefix='p30w-visibility-'))
    print('离线巡检',site,cfg['maps'][site]['label'],arm,tmp,flush=True)
    run.sim.tx.prepare(tmp/arm/'alert',cfg['maps'])
    run.job((tmp,model,cfg['model']['margin'],site,arm))
    result=audit.audit((tmp,cfg,model,site,arm))
    for name,group in zip(('任务','回执','点检','过程'),result,strict=True):
        audit.csv_out(tmp/(name+'.csv'),group)
        original=[r for r in read(t/'核验'/(name+'.csv')) if r['site']==site and r['arm']==arm]
        require(original==read(tmp/(name+'.csv')),'replay different: '+name)
    r=result[0][0]
    value=0 if r['clean'] else 3
    write(tmp/'验收.json',dict(offline=True,exit_status=value,result=read(tmp/'任务.csv')[0]))
    print('逐拍与封存一致',r['reason'],'签收',r['signed'],'处，占道许可重叠',r['overlap_ms'],
          'ms，无目标停车',r['empty_stop'],'待复核' if value else '仿真通过')
    return value

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='按冻结场景离线运行。')
    parser.add_argument('site',choices=[f'M{n}' for n in range(301,333)])
    parser.add_argument('arm',choices=run.MODES)
    opts=parser.parse_args()
    raise SystemExit(simulate(opts.site,opts.arm))
