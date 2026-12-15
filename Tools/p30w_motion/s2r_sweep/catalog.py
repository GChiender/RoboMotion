"""Append the sealed offline batches to an isolated copy of the previous catalog."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='ab362f21f48b07803471f5801b6a38dd1ba3bfa2dd9625432124ac9a08350905'
ROOT=Path('视觉/起点与转向01')
KEYS={'汇总/分组':'groups','汇总/配对':'pairs','汇总/调度':'dispatch','汇总/路线':'routes'}
for phase,prefix in [('宽带核验',''),('原带核验','standard_')]:
    for name,key in zip(['任务','签收','点检','时序','入区'],['jobs','steps','photos','ticks','entries']):
        if not prefix or key!='entries':KEYS[phase+'/'+name]=prefix+key
for path,cols in {
    '地图':{'目录':'atlas','布局':'sites','分段':'segments'},
    '驱动':{'积分':'actuator','比较':'comparison'},
    'clock/正式':{'节拍匹配':'clock_match','切换':'switch','边沿敏感性':'edge','时钟与完整性':'clock',
        '逐轴':'joints','节拍异常':'jitter','相位对照':'phase','敏感性':'sensitivity','读入等价范围':'range'},
    'eyes/正式':{'帧':'frames','标签':'labels','任务':'timing'},
    'envelope/正式':{'planar':'planar','avoid_clear':'indirect','direct_clear':'direct'},
    'seeded/正式':{'初态':'initial','逐段':'window'}
}.items():
    for col,key in cols.items():KEYS[path+'/'+col]=key


def views(db):
    for prefix,n in [('sweep_',224),('sweep_standard_',32)]:
        for table,fields in [('jobs','site,kind'),('ticks','site,kind,t')]:
            db.execute(f'CREATE UNIQUE INDEX {prefix}{table}_key ON {prefix}{table}({fields})')
        sql=f"""SELECT count(*) FROM {prefix}jobs a JOIN
          (SELECT site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM {prefix}ticks GROUP BY 1,2) b USING(site,kind)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n"""
        require(db.execute(sql).fetchone()==(n,),'time balance')
    db.executescript("""
    CREATE UNIQUE INDEX sweep_schedule ON sweep_dispatch(plan,site,kind);
    CREATE UNIQUE INDEX sweep_grid ON sweep_atlas(grid_cm);
    CREATE UNIQUE INDEX sweep_seed ON sweep_initial(series,arm);
    CREATE VIEW sweep_worlds AS SELECT a.* FROM sweep_atlas a JOIN
        (SELECT * FROM refuge_worlds UNION ALL SELECT site,label,family,grid_cm FROM sweep_sites)
         USING(site,label,family,grid_cm) JOIN files f ON f.path=a.source;
    CREATE VIEW sweep_runs AS SELECT j.*,r.label AS scene,r.family,f.path FROM
       (SELECT * FROM sweep_jobs UNION ALL SELECT * FROM sweep_standard_jobs) j
       JOIN sweep_worlds r USING(site)
       JOIN files f ON f.path='视觉/起点与转向01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW sweep_cases AS SELECT d.*,r.path,r.episodes,r.overlap_ms,r.unsigned,r.stable_margin_ms,r.optical_consistency
       FROM sweep_dispatch d LEFT JOIN sweep_runs r USING(plan,site,kind,trace);
    CREATE VIEW sweep_pairs_review AS SELECT p.*,a.path AS before_path,b.path AS after_path
       FROM sweep_pairs p JOIN sweep_runs a ON a.site=p.site AND a.trace=p.before AND a.plan='standard'
       JOIN sweep_runs b ON b.site=p.site AND b.trace=p.after AND b.plan='buffer';
    CREATE VIEW sweep_seeded AS SELECT t.*,f.path FROM sweep_initial t JOIN files f
         ON f.path='视觉/起点与转向01/seeded/正式/'||t.series||'_'||t.arm||'.npz' AND f.sha256=t.trace;
    CREATE VIEW sweep_forced AS SELECT t.*,f.path FROM sweep_actuator t JOIN files f
         ON f.path='视觉/起点与转向01/驱动/'||t.series||'_'||t.arm||'.npz' AND f.sha256=t.trace;
    """)
    for sql,expected in [
        ('SELECT count(*),count(distinct family),count(distinct grid_cm) FROM sweep_worlds',(288,107,288)),
        ('SELECT count(*),sum(truncated),count(scene) FROM sweep_runs',(256,0,256)),
        ('SELECT count(*),count(path),sum(started),sum(device) FROM sweep_cases',(256,256,256,0)),
        ('SELECT count(*) FROM sweep_routes',(32,)),
        ('SELECT count(*) FROM sweep_pairs_review',(32,)),
        ('SELECT count(*) FROM sweep_photos',(672,)),
        ('SELECT count(*) FROM sweep_standard_photos',(96,)),
        ('SELECT count(*) FROM sweep_seeded',(30,)),
        ('SELECT count(*) FROM sweep_forced',(30,))]:
        actual=db.execute(sql).fetchone()
        require(actual==expected,'view '+sql+' '+str(actual))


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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'sweep',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='sweep_'+KEYS[name]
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
              layers=len(used),runs=256,replays=60,layouts=288)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
