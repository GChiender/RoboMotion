"""Append the sealed offline batches to an isolated copy of the previous catalog."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='9c15b410042e88072a8010184b42dea3cbf4fe9b0e603b4bd1e3a2ad6ccf39be'
ROOT=Path('视觉/全长横穿01')
KEYS={'汇总/分组':'groups','汇总/配对':'pairs','汇总/调度':'dispatch','汇总/路线':'routes'}
for phase,prefix in [('核验',''),('降速核验','slow_')]:
    for name,key in zip(['任务','签收','点检','时序','入区'],['jobs','steps','photos','ticks','entries']):
        KEYS[phase+'/'+name]=prefix+key
for phase,prefix in [('整段/开发','dev'),('整段/复查','review')]:
    KEYS[phase+'/比较']=prefix+'_metrics'
    KEYS[phase+'/记录']=prefix+'_records'
for path,cols in {
    '停转核验':{'时标':'clock','镜头':'optic','复查':'contrast','选择':'selection'},
    'ground/正式':{'轮速':'wheels','影像':'video','逐侧':'sides','板时':'board','巡检':'drift','双路':'dual'},
    'aim/正式':{'末段对照':'ends','终段检查':'last','分组':'aim'},
    'optics/正式':{'遮挡复验':'rays'}
}.items():
    for col,key in cols.items():KEYS[path+'/'+col]=key
for trial in ('dev','test','extended'):
    for name,key in zip(['任务','签收','照片'],['jobs','steps','photos']):
        KEYS['aim/正式/'+trial+name]='aim_'+trial+'_'+key


def views(db):
    for prefix in ('passage_','passage_slow_'):
        for table,fields in [('jobs','site,kind'),('ticks','site,kind,t'),('entries','site,kind,event')]:
            db.execute(f'CREATE UNIQUE INDEX {prefix}{table}_key ON {prefix}{table}({fields})')
        sql=f"""SELECT count(*) FROM {prefix}jobs a JOIN
          (SELECT site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM {prefix}ticks GROUP BY 1,2) b USING(site,kind)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n"""
        require(db.execute(sql).fetchone()==((400,) if prefix=='passage_' else (80,)),'time balance')
    db.executescript("""
    CREATE UNIQUE INDEX passage_schedule ON passage_dispatch(batch,site,kind);
    CREATE VIEW passage_runs AS SELECT j.*,r.label AS scene,r.family,f.path FROM
       (SELECT 'main' AS batch,* FROM passage_jobs UNION ALL SELECT 'slow',* FROM passage_slow_jobs) j
       JOIN refuge_sites r USING(site)
       JOIN files f ON f.path='视觉/全长横穿01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW passage_cases AS SELECT d.*,r.path,r.episodes,r.overlap_ms,r.unsigned,r.stable_margin_ms,r.optical_consistency
       FROM passage_dispatch d LEFT JOIN passage_runs r USING(batch,site,kind,trace);
    CREATE VIEW passage_comparison AS SELECT p.*,a.path AS before_path,b.path AS after_path
       FROM passage_pairs p JOIN passage_runs a ON a.site=p.site AND a.kind=p.first AND a.trace=p.before AND a.batch='main'
       JOIN passage_runs b ON b.site=p.site AND b.kind=p.second AND b.trace=p.after AND
           b.batch=CASE WHEN p.treatment='wide_crawl' THEN 'slow' ELSE 'main' END;
    CREATE VIEW passage_switch AS SELECT * FROM passage_clock WHERE slot=0;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(truncated),count(scene) FROM passage_runs',(480,0,480)),
        ('SELECT count(*),count(path),sum(started),sum(device) FROM passage_cases',(592,480,480,0)),
        ('SELECT count(*),sum(connected) FROM passage_routes',(32,16)),
        ('SELECT count(*),count(after_path) FROM passage_comparison',(256,256)),
        ('SELECT count(*) FROM passage_photos',(1200,)),
        ('SELECT count(*) FROM passage_slow_photos',(240,)),
        ('SELECT count(*) FROM passage_switch',(8,)),
        ('SELECT count(*) FROM passage_review_records',(30,)),
        ('SELECT count(*) FROM passage_dev_records',(30,))]:
        require(db.execute(sql).fetchone()==expected,'view '+sql)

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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'passage',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='passage_'+KEYS[name]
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
              layers=len(used),runs=480,aim_runs=62,layouts=256)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
