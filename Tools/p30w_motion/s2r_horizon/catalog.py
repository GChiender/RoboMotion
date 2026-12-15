"""Build an offline evidence catalog. Include the old control traces for reproducibility."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require
MOTION=Path('视觉/跨步复核01')
TREES=[MOTION,Path('原厂策略闭环/转向机理01'),Path('视觉/转向约束01'),Path('视觉/到位策略01'),Path('视觉/停车定位01')]
SIZES=[3044,38,28,3504,3360]
PREFIX=['patrol','drive','camera','history','old']
KEYS={'对照/地图':'layouts','对照/汇总':'scores','对照/成对':'pairs','对照/共同点':'shared','对照/跨步':'lags',
      '核验/任务':'runs','核验/逐步':'steps','核验/判定':'arrivals','核验/恢复':'resume','核验/回执':'acks',
      '核验/决策':'actions','核验/点检':'receipts','停车/停车':'holds','停车/过程':'dwell','余转互换/互换':'switch',
      '任务/新图设计':'fresh','任务/留一图':'fold','时序峰值':'timing','四格对照':'contrast','逐拍差分':'diff',
      '复验':'review','复验回放':'replay','逐轴':'axes','余转输入':'clocks','轮腿/余转':'tail','D2/逐侧':'d2',
      'D1/逐侧':'d1','复核/任务':'previous','逐图三组':'original'}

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
        for name,key,n in [('patrol_layouts','model,site',130),('patrol_runs','model,site,method',390),
            ('patrol_switch','event,lead_ms,"group"',96),('patrol_steps','site,model,step,method',8338),
            ('patrol_shared','site,model,step',2726),('patrol_fold','site,step',336),('patrol_fresh','site',24),
            ('patrol_dwell','site,method,elapsed_ms',360),('history_previous','model,site,method',212),
            ('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f"create unique index idx_{name} on {name}({key})")
            require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        con.execute("""create view outcomes as select batch,method,maps,completed,coverage,paired,
           mean_deg,p95_deg,mean_mm,p95_mm from patrol_scores where scope='all'""")
        con.execute("""create view incomplete as select site,method,layout,steps,tasks,signed,reason,
            drift_alarm,alarm_source,true_mm from patrol_runs where strict=0 and model='sr9'""")
        con.execute("""create view regressions as select site,layout,prior_reason,screen_reason
           from patrol_layouts where model='sr9' and base_strict=1 and screen_strict=0""")
        con.execute("""create view traces as select a.site,a.method,a.model,a.path,a.trace,a.prior_task
            from patrol_runs a join files f on f.sha256=a.trace and f.path=a.path""")
        con.execute("""create view turns as select a.event,a."group",a.observed,a.camera,a.yaw,a.leg_rmse,
            a.wheel_rmse,a.switch_rad,a.peak_tilt,a.unstable from patrol_switch a where lead_ms=0""")
        require(con.execute('select count(*),count(distinct trace),sum(prior_task) from traces').fetchone()==(390,331,212),'route')
        require(con.execute('select count(distinct shape) from patrol_layouts').fetchone()==(124,),'geometry')
        require(con.execute('select site from regressions').fetchall()==[('P33',)],'failure')
        require(con.execute("select sum(unstable) from patrol_switch").fetchone()==(2,),'unstable')
        require(con.execute("select sum(verified_ticks),sum(verified_frames) from patrol_holds").fetchone()==(75290,160),'zero')
        require(con.execute("select sum(completed),sum(coverage) from outcomes where batch='new'").fetchone()==(69,69),'novel')
        require(con.execute("select count(*) from patrol_runs q join history_previous h on q.trace=h.trace and q.path=h.path and q.prior_task=1").fetchone()==(212,),'link')
        require(con.execute('pragma integrity_check').fetchone()==('ok',),'integrity')
    print(dict(tables=len(src)+3,views=5,records=sum(r['rows'] for r in src),files=len(artifacts),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
