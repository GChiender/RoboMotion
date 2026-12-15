"""Build an offline evidence catalog. Include the old control traces for reproducibility."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require
MOTION=Path('视觉/到位策略01')
PRIOR=Path('视觉/停车定位01')
TREES=[MOTION,Path('原厂策略闭环/初速置信01'),Path('视觉/恢复抗扰01'),Path('视觉/静态画面01'),PRIOR]
SIZES=[3504,35,657,27,3360]
PREFIX=['patrol','drive','recover','still','old']
KEYS={'对照/逐图':'sites','对照/同点':'steps','对照/汇总':'scores','复核/任务':'runs','复核/到位':'arrivals',
      '复核/点检':'photos','复核/回执':'records','复核/恢复':'restart','复核/修正':'actions','心跳复核':'heartbeats',
      '停车延长/延长':'extended','干预截断/截断':'cuts','训练/策略选择':'decisions','物理分支/分支':'outcomes',
      '历史启动时延':'delay','复验/指标':'review','逐轴':'axes','核验/配对':'pairs','核验/误差界':'bounds',
      '成对事件':'events','事件汇总':'summary','逐图三组':'sites'}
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
        for name,key,n in [('patrol_sites','site,model',106),('patrol_steps','site,model,step',None),
            ('patrol_runs','method,site,model',212),('patrol_decisions','site,step',465),
            ('patrol_outcomes','site,step,arm',2325),('patrol_extended','site,mode,offset',32),
            ('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f"create unique index idx_{name}_{key.split(',')[-1]} on {name}({key})")
            if n is not None:
                require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        con.execute("create view unresolved as select * from patrol_sites where policy_strict=0")
        con.execute("create view regressions as select * from unresolved where base_strict=1")
        con.execute("""create view outcomes as select model,cohort,count(*) n,sum(base_strict) original,
            sum(policy_strict) candidate from patrol_sites group by model,cohort""")
        con.execute("""create view stops as select e.site,e.mode,e.offset,h.confirmed_ms original_ms,e.zero_ms,
            e.confirmed_ms,e.peak_mm,e.post_permits,e.trace from patrol_extended e join patrol_heartbeats h
            on e.original_trace=h.trace and h.site=e.site and h.name=e.name and h.mode=e.mode""")
        con.execute("""create view traces as select a.site,a.method,a.model,f.path,a.trace from patrol_runs a
            join files f on f.sha256=a.trace and f.path=a.path""")
        require(con.execute('select count(*),count(distinct path) from traces').fetchone()==(212,212),'route')
        require(con.execute("select sum(n),sum(original),sum(candidate) from outcomes where model='sr9'").fetchone()==(100,94,95),'main')
        require(con.execute("select count(distinct shape) from patrol_sites where model='sr9'").fetchone()==(100,),'geometry')
        require(con.execute("select site from regressions where model='sr9' order by site").fetchall()==[('P06',),('P36',)],'loss')
        require(con.execute("select count(*),sum(post_permits),sum(confirmed_ms>0) from stops").fetchone()==(32,0,32),'stop')
        require(con.execute('pragma integrity_check').fetchone()==('ok',),'integrity')
    print(dict(tables=len(src)+3,views=5,records=sum(r['rows'] for r in src),files=len(artifacts),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
