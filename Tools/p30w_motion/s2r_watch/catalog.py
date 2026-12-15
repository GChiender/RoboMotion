"""Read-only source map plus joined patrol evidence. Local SQLite, no server connection."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='a5ca3e2d731dfec774b46786475a001b463a7c2e6be22cf7f52b969ce6a58a36'
ROOT=Path('视觉/候位调度01')
KEYS={'调度复核':'verdict','路线判定':'routes','fit/可辨识性':'rank','fit/板时轮底':'support','fit/组间':'groups','fit/跨动作':'sitting',
      'fit/转向对照':'turn','fit/转向逐轴':'axes','fit/髋轴复核':'hip',
      'time/分段':'intervals','time/原门控':'history','time/对照':'assumptions','time/换算':'convert',
      'time/接收':'arrival','time/期限':'deadlines','time/相位':'offset','time/相邻':'handoffs','time/突增':'spikes',
      'time/窗口':'windows','time/速率':'drift','time/重估':'sync',
      'pack/运行文件':'runtime','pack/直接依赖':'artifacts','pack/对照':'isolation','pack/包版本':'packages'}
for folder,prefix in [('核验',''),('对时','phase_')]:
    for key,val in zip(['任务','签收','时序','点检','配对'],['jobs','steps','ticks','photos','pairs']):
        KEYS[folder+'/'+key]=prefix+val


def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX watch_key ON watch_jobs(site,kind,branch);
    CREATE UNIQUE INDEX watch_event ON watch_ticks(site,kind,branch,t);
    CREATE UNIQUE INDEX watch_phase_key ON watch_phase_jobs(site,kind,branch);
    CREATE UNIQUE INDEX watch_phase_event ON watch_phase_ticks(site,kind,branch,t);
    CREATE VIEW watch_runs AS SELECT j.*,s.label,s.family,f.path FROM watch_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path=CASE WHEN j.branch='prior'
       THEN '视觉/盲口观察01/' ELSE '视觉/候位调度01/' END ||j.source AND f.sha256=j.trace;
    CREATE VIEW watch_shift AS SELECT j.*,s.label,s.family,f.path FROM watch_phase_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path='视觉/候位调度01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW watch_comparison AS SELECT p.*,b.label,b.family,b.provider,b.high_ms,b.still500,b.truncated,
      a.path AS original_path,b.path AS watch_path FROM watch_pairs p
      JOIN watch_runs a ON a.site=p.site AND a.kind=p.kind AND a.trace=p.old AND a.branch!='watch'
      JOIN watch_runs b ON b.site=p.site AND b.kind=p.kind AND b.trace=p.new AND b.branch='watch';
    CREATE VIEW watch_risk AS SELECT site,branch,kind,overlap_ms,high_ms,entry_ms,release_ms,gap_mm,reason,path FROM watch_runs
      WHERE passed=0 UNION ALL SELECT site,branch,kind,overlap_ms,high_ms,entry_ms,release_ms,gap_mm,reason,path
      FROM watch_shift WHERE passed=0;
    CREATE VIEW watch_portability AS SELECT kind,count(*) AS n,sum(archive) AS archived,
      sum(CASE WHEN archive=0 AND p101=0 AND blind=0 THEN 1 ELSE 0 END) AS missing FROM watch_artifacts GROUP BY kind;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(strict),sum(passed),sum(signed),sum(steps),sum(truncated) FROM watch_runs',(144,128,62,384,2411,1)),
        ('SELECT count(*),sum(old_ok),sum(new_ok) FROM watch_comparison WHERE target=1',(56,6,24)),
        ('SELECT count(*) FROM watch_shift',(48,)),
        ('SELECT count(*) FROM watch_phase_pairs WHERE phase_ms=0',(16,)),
        ('SELECT count(*),sum(strict) FROM watch_steps',(2411,2411)),
        ('SELECT count(*),sum(signed) FROM watch_photos',(384,384)),
        ('SELECT count(*) FROM watch_ticks',(73950,)),
        ('SELECT count(*) FROM watch_axes',(3648,)),
        ('SELECT count(*) FROM watch_turn',(192,)),
        ('SELECT count(*) FROM watch_support',(5041,)),
        ('SELECT sum(n),sum(matched) FROM watch_arrival',(457691,457559)),
        ('SELECT count(*) FROM watch_handoffs',(5300,)),
        ('SELECT count(*) FROM watch_packages',(39,)),
        ('SELECT count(*) FROM watch_runtime',(1279,)),
        ('SELECT sum(n),sum(archived),sum(missing) FROM watch_portability',(403,98,74)),
        ('SELECT count(*),count(distinct grid_cm),count(distinct family) FROM n_sites',(224,224,99))]:
        got=db.execute(sql).fetchone()
        require(got==expected,str([sql,got,expected]))
    for prefix,n in [('',144),('phase_',48)]:
        count=db.execute(f"""SELECT count(*) FROM watch_{prefix}jobs a JOIN
          (SELECT site,kind,branch,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM watch_{prefix}ticks GROUP BY 1,2,3) b USING(site,kind,branch)
          WHERE b.ms=a.overlap_ms AND b.h=a.high_ms AND 20*b.n=a.horizon_ms""").fetchone()
        require(count==(n,),'coverage')
def build(o,old,out,digest):
    src=o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==digest,'source integrity')
    files=check(src)
    files[src/'SHA256SUMS']=digest
    with tempfile.TemporaryDirectory(dir=out) as d:
        part=Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db,db:
            used=set()
            for file,key in sorted(files.items()):
                rel=file.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'watch',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='watch_'+KEYS[name]
                count,columns=table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(used==set(KEYS),'tables incomplete')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            result=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
              csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
              tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
              views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
              layers=len(used),runs=192,layouts=224)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
