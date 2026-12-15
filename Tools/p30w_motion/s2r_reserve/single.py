"""Reproduce one offline graph and independently compare all of its observations."""
import csv,os,sys,tempfile
from pathlib import Path
from . import experiment as e,review,transfer
from s2r_visibility import directory
from s2r_mission.branch import read,csv_out,require

X=e.learn.HERE
def rows():
    prior=directory.read()
    columns={f'{arm}_{field}':None for arm in e.ARMS for field in ('complete','clean','overlap_ms','empty_stop')}
    table={r['site']:dict(r,**columns) for r in prior}
    summary=read(X/'核验/任务.csv')
    for m in read(X/'地图/布局.csv'):
        site=m['site']
        r=dict.fromkeys(prior[0])
        r.update(columns)
        r.update(site=site,label=m['label'],family=m['family'],width_m=9,height_m=8,boxes=int(m['boxes']),
                 series='制动与灰边',grid_cm=m['grid_cm'],source='视觉/横穿余量01/地图/地图.json')
        for arm in e.ARMS:
            item,=[t for t in summary if (t['site'],t['arm'])==(site,arm)]
            r.update(kind=item['kind'],crossing_provider=item['provider'])
            for name in ('complete','clean','overlap_ms','empty_stop'):
                r[arm+'_'+name]=int(item['strict' if name=='complete' else name])
        table[site]=r
    require(len(table)==len({r['grid_cm'] for r in table.values()})==224,'coverage')
    return table

def run(site,arm,stress):
    cfg,model=(transfer.plan if stress else e.plan)(X)
    record=X/('轮地' if stress else '三组')
    audit=X/('压力' if stress else '核验')
    require(cfg==review.read(record/'验证前冻结.json') and [site,arm] in cfg['jobs'],'invalid scenario')
    out=Path(tempfile.mkdtemp(prefix='p30-reserve-'))
    print('本机离线仿真',site,arm,'轮地参数对照' if stress else 'SR9',out,flush=True)
    e.previous.sim.tx.prepare(out/arm/'mask/alert',cfg['maps'])
    receipt=(transfer.task if stress else e.job)((out,model,cfg,site,arm))
    official=review.read(record/'回执.json')
    require(receipt==official[cfg['jobs'].index([site,arm])],'trace changed')
    result=review.one((out,cfg,model,site,arm))
    for name,data in zip(('任务','回执','点检','过程','轮控'),result,strict=True):
        path=out/(name+'.csv')
        if data:csv_out(path,data)
        subset=[r for r in read(audit/path.name) if r['site']==site and r['arm']==arm]
        require(subset==(read(path) if data else []),'replay mismatch')
    r=result[0][0]
    status=0 if r['clean'] else 3
    e.write(out/'验收.json',dict(simulation_only=True,matching=True,stress=stress,exit_status=status,
        row=read(out/'任务.csv')[0],proof=receipt))
    print('签收',r['signed'],'许可重叠',r['overlap_ms'],'ms','额外停车',r['empty_stop'],'仿真通过' if not status else '待复核')
    return status

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['list']:
        emit=csv.DictWriter(sys.stdout,fieldnames=list(next(iter(rows().values()))),lineterminator='\n')
        emit.writeheader()
        emit.writerows(rows().values())
    elif len(args)==2 and args[0]=='patrol' and args[1] in rows():
        if args[1].startswith('N'):raise SystemExit(run(args[1],'prior',False))
        cmd=directory.launch(args[1])
        os.execv(cmd[0],cmd)
    elif len(args) in (3,4) and args[0]=='site' and args[2] in e.ARMS and (len(args)==3 or args[3]=='m57'):
        raise SystemExit(run(args[1],args[2],len(args)==4))
    else:raise SystemExit('rerun.sh list | patrol F01 | site N405 gray | site N411 brake m57')
