"""Build an offline evidence catalog. Include the old control traces for reproducibility."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require
MOTION=Path('视觉/停车定位01')
PRIOR=Path('视觉/视场巡检01')
TREES=[MOTION,Path('原厂策略闭环/坡度辨识01'),Path('视觉/到位复验01'),Path('视觉/双路时效复验01'),PRIOR]
SIZES=[3360,28,571,15,2807]
PREFIX=['patrol','tilt','arrival','clock','old']
KEYS={'逐图三组':'sites','途中复核/任务':'slip','观测区间':'matched','同长对照/单变量':'friction',
      '坐标检查/复验':'veto','坐标检查/精度':'rounding','分向逐轴':'axes','静态误差':'errors','轮高扰动':'height',
      '同段':'compare','全段事件':'events','合流敏感性':'samples','逐侧':'frames','逐对':'pairs','路线审核/任务':'baseline'}
for tag,p in [('视场','wide'),('扩测','extended'),('阻尼','drag'),('新图','novel'),('','main'),('限速','slow')]:
    for label,field in [('任务','runs'),('回执','acks'),('点检','photos'),('恢复','resets'),('连续零速','stops')]:
        KEYS[tag+'复核/'+label]=p+'_'+field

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
        for name,key,n in [('patrol_sites','site',80),('patrol_sites','shape',80),('patrol_friction','site,model,mu',20),
            ('patrol_veto','site,model',4),('patrol_rounding','site,precision',320),('patrol_wide_runs','site',70),
            ('patrol_novel_runs','site,method',30),('patrol_slip','site,model,scenario',20),
            ('patrol_matched','site,seed',99),('files','path',sum(SIZES)),('sources','table_name',len(src))]:
            con.execute(f"create unique index idx_{name}_{key.split(',')[-1]} on {name}({key})")
            require(con.execute('select count(*) from '+name).fetchone()==(n,),name)
        con.execute('create view changes as select * from patrol_sites where standard!=lens or standard!=drag')
        con.execute('create view outcomes as select cohort,count(*) n,sum(standard),sum(lens),sum(drag) from patrol_sites group by cohort')
        con.execute('create view restored_without_updates as select * from patrol_friction where restart is not null')
        con.execute('create view holdout as select * from patrol_novel_runs')
        require(con.execute('select * from outcomes order by cohort').fetchall()==[('known',70,63,64,64),('new',10,10,10,10)],'cohorts')
        require(con.execute('select count(*) from restored_without_updates').fetchone()==(4,),'original fault')
        require(con.execute('select sum(new_command_after),count(restart) from patrol_veto').fetchone()==(0,0),'veto')
        require(con.execute('select count(distinct plant),sum(steps),sum(signed) from holdout').fetchone()==(20,606,90),'new maps')
        require(con.execute('pragma integrity_check').fetchone()==('ok',),'integrity')
    print(dict(tables=len(src)+3,views=4,records=sum(r['rows'] for r in src),files=len(artifacts),sha256=sha(db)))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
