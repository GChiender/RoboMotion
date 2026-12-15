"""Build an offline evidence catalog. Include the old control traces for reproducibility."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require
MOTION=Path('视觉/定位更新01')
PRIOR=Path('视觉/停车定位01')
TREES=[MOTION,Path('原厂策略闭环/滚动初速01'),Path('视觉/图像冻结辨识01'),Path('视觉/外参时标01'),PRIOR]
SIZES=[2711,55,18,14,3360]
PREFIX=['patrol','drive','texture','clock','old']
KEYS={'逐环境':'sites','前缀/正常窗口':'rounding','前缀/抖动':'jitter','灵敏度/恢复前拦截':'sensitivity',
      '全量复核/任务':'runs','全量复核/回执':'acks','全量复核/复位':'releases','全量复核/点检':'photos',
      '逐图三组':'sites','逐轴':'axes','最差单窗':'worst','窗诊断':'segments','复验/指标':'scores',
      '按事件':'events','按首帧':'first','原始汇总':'totals','原场/frames':'frames','原场/bounds':'bounds',
      '合成/frames':'simulation','合成/events':'events','D2/事件':'review','一致性/复验/指标':'consensus'}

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
        for name,key,n in [('patrol_sites','site',80),('patrol_sites','shape',80),('patrol_sites','trace',80),
            ('patrol_runs','method,site,model,digits',160),('patrol_rounding','site,digits',400),
            ('patrol_jitter','site,model,method,peak_mm',16),('old_sites','site',80),
            ('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f"create unique index idx_{name}_{key.split(',')[-1]} on {name}({key})")
            require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        con.execute("create view unresolved as select * from patrol_sites where strict=0")
        con.execute("create view outcomes as select cohort,count(*) n,sum(baseline) original,sum(strict) candidate from patrol_sites group by cohort")
        con.execute("create view incidents as select digits,method,count(*) n,sum(prevented) prevented,sum(nonzero) motion from patrol_runs where method not in ('clean','legacy') group by digits,method")
        con.execute("create view missing_receipts as select * from patrol_photos where method='clean' and digits=4 and signed=0")
        con.execute("""create view traces as select a.site,a.method,a.digits,a.model,f.path,a.trace from patrol_runs a
            join files f on f.sha256=a.trace and f.groupset='patrol' and f.path like '%/trace.npz'
            and instr(f.path,'/'||a.method||'/45/')>0 and (case when a.digits=0 then
            instr(f.path,'/典型/')+instr(f.path,'/冻结/') else instr(f.path,'/'||a.digits||'/'||a.method||'/45/') end)>0""")
        require(con.execute('select count(*),count(distinct path) from traces').fetchone()==(160,160),'route')
        require(con.execute('select * from outcomes order by cohort').fetchall()==[('known',70,64,63),('new',10,10,10)],'cohorts')
        require(con.execute("select count(*) from patrol_sites a join old_sites b using(site,shape) where a.prior_trace=b.lens_trace").fetchone()==(80,),'original')
        require(con.execute("select sum(steps),sum(signed) from patrol_sites").fetchone()==(1608,231),'receipts')
        require(con.execute("select site,station from missing_receipts").fetchall()==[('P46',2)],'unsigned')
        require(con.execute('select count(*) from clock_frames').fetchone()==(10602,),'frame coverage')
        require(con.execute('select sum(detected) from patrol_jitter where peak_mm>0').fetchone()==(3,),'counterexamples')
        require(con.execute('pragma integrity_check').fetchone()==('ok',),'integrity')
    print(dict(tables=len(src)+3,views=5,records=sum(r['rows'] for r in src),files=len(artifacts),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
