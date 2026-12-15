"""Verified local project index, including recovered historical references."""
from contextlib import closing
from pathlib import Path
import sqlite3,sys
from . import slide
from s2r_contactfit import catalog as old
from s2r_settle.catalog import sha,put,table,relative,check,require

TREES=[Path('视觉/停靠裕量01'),Path('原厂策略闭环/惯性对齐01'),Path('视觉/双向预测01'),*old.TREES]
SIZES=[5926,25,20,*old.SIZES]
PREFIX=['sim','motion','sync',*old.PREFIX]
KEYS={**old.KEYS,'对照/全组':'routes','对照/首变':'prefix','对照/统计':'scores','对照/故障':'loss','中止':'veto',
      '窗口':'windows','轮时序':'lag','轮时序逐轴':'lag_axis','传感':'sensors','延停/同起点':'fork',
      '延停/过程':'series','共模/筛选':'proof','故障目标':'missing','D2/探索/汇总':'intent','D2/汇总':'gate'}
for name,alias in [('全图','main'),('按需','gate'),('共模','straight'),('压力','stress'),('时序延长','extra')]:
    for key,tag in [('任务','runs'),('停车','hold'),('回执','acks'),('恢复','release'),('点检','photos')]:
        KEYS[name+'核验/'+key]=alias+'_'+tag

def run(root,db):
    require(not db.exists() and not db.is_symlink(),'new target required')
    src=[];artifacts=[];fields=[]
    with closing(sqlite3.connect(db)) as con,con:
        for d,prefix,size in zip(TREES,PREFIX,SIZES,strict=True):
            folder=root/d
            verified=check(folder)
            verified[folder/'SHA256SUMS']=sha(folder/'SHA256SUMS')
            require(len(verified)==size,'coverage')
            for f,digest in sorted(verified.items()):
                rel=f.relative_to(root).as_posix()
                artifacts.append(dict(path=rel,groupset=prefix,bytes=f.stat().st_size,sha256=digest))
                if f.suffix!='.csv':continue
                tag=f.relative_to(folder).with_suffix('').as_posix()
                relation=prefix+'_'+KEYS.get(tag,'data%03d'%len(src))
                count,headers=table(con,f,relation)
                src.append(dict(path=rel,table_name=relation,rows=count,sha256=digest))
                fields.extend(dict(table_name=relation,field=k,origin=v) for k,v in headers.items())
        for name,rows in [('sources',src),('files',artifacts),('fields',fields)]:put(con,name,rows)
        evidence,series=slide.run(root/TREES[0])
        put(con,'slip',evidence)
        put(con,'slip_baseline',series)
        for name,key,n in [('sim_routes','model,method,site',536),('sim_prefix','model,site,test,arm',320),
          ('sim_scores','model,arm',8),('sim_loss','site,injection,method',32),('sim_veto','batch,site,model,method,condition',69),
          ('sim_fork','site,arm',50),('sim_series','site,arm,at_ms',3000),('sim_proof','site',124),
          ('motion_windows','event,mode',92),('motion_lag','event,mode,delay_ms',24),
          ('sync_missing','batch,method',10),('slip','site,method,injection',32),('slip_baseline','site,injection,elapsed_ms',len(series)),
          ('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f'create unique index idx_{name} on {name}({key})')
            require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        views={
          'routes':'''select s.*,a.bytes from sim_routes s join files a on s.source=a.path and s.trace=a.sha256''',
          'regressions':'''select site,layout,method,reason from routes where model='sr9' and outcome<0''',
          'recoveries':'''select site,layout,method,reason from routes where model='sr9' and outcome>0''',
          'gaps':'''select site,layout,method,reason,steps,tasks,signed from routes where model='sr9' and strict=0''',
          'slip_delays':'''select a.*,b.alarm_mm,b.reason from slip a join sim_loss b using(site,injection,method,trace)''',
          'gyro':'''select batch,mode,delay_ms,avg(gyro) gyro_rmse,avg(leg) leg_rmse,avg(wheel) wheel_rmse,
                     max(max_leg) worst_leg,max(max_wheel) worst_wheel from motion_lag group by batch,mode,delay_ms''',
          'ledger':' union all '.join('select * from sim_'+p+'_runs' for p in ['main','stress','extra','straight','gate']),
          'hold_impact':'''select arm,count(*) trials,sum(reason!='none') alarms,max(max_mm) worst_mm,
                   max(max_deg) worst_deg from sim_fork group by arm''',
          'clock':'select * from stop_frames where source<>"raw_imu"'}
        for name,sql in views.items():con.execute('create view '+name+' as '+sql)
        for query,result in [('select count(*),sum(reused),count(distinct site) from routes',(536,209,124)),
                 ('select count(*) from regressions',(2,)),('select count(*) from recoveries',(8,)),
                 ('select count(*),sum(over80_ms is not null),count(distinct trace) from slip_delays',(32,28,10)),
                 ('select count(*) from ledger',(374,)),('select count(*) from clock',(2,)),
                 ('select sum(strict),count(*) from routes where model="sr9" and method="common"',(119,124)),
                 ('select count(*) from sim_extra_runs where strict=1',(3,)),('pragma integrity_check',('ok',))]:
            require(con.execute(query).fetchone()==result,query)
    print(dict(tables=len(src)+5,views=len(views),records=sum(r['rows'] for r in src),files=len(artifacts),
               extra_rows=len(evidence)+len(series),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
