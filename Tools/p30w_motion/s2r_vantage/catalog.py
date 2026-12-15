"""Read-only source map plus joined patrol evidence. Local SQLite, no server connection."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='15e11019d4607f06e11e752a6c46e065c34bbbd05f820ec0883562729b41bf84'
ROOT=Path('视觉/绕行观察01')
KEYS={'核验/任务':'jobs','核验/签收':'steps','核验/时序':'ticks','核验/入区':'entries',
      '核验/点检':'photos','核验/分组':'groups','核验/路线':'routes','核验/调度':'dispatch',
      'contact/左后重点':'focus','contact/可辨识性':'rank','contact/组间':'contact',
      'timing/配对':'origin','timing/横穿':'passages','timing/分组':'causes',
      'vision/服务':'service','vision/窗口':'windows','vision/队列':'queue','vision/决策':'decisions',
      'vision/事件':'events','vision/分组':'vision','vision/预算':'budget'}
for group,prefix in [('开发','dev_'),('复查','review_')]:
    for name,val in [('转向','turn'),('分轴','axes'),('接触','loads'),('时移','shift')]:
        KEYS['contact/'+group+name]=prefix+val


def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX vantage_key ON vantage_jobs(layout,site,kind);
    CREATE UNIQUE INDEX vantage_event ON vantage_ticks(layout,site,kind,t);
    CREATE UNIQUE INDEX vantage_point ON vantage_entries(layout,site,kind,event);
    CREATE VIEW vantage_runs AS SELECT j.*,s.label AS scene,s.family,f.path FROM vantage_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path=(CASE WHEN j.layout='old'
       THEN '视觉/盲口绕行01/' ELSE '视觉/绕行观察01/' END)||j.source AND f.sha256=j.trace;
    CREATE VIEW vantage_comparison AS SELECT d.*,r.path AS old_path,j.path,j.label,j.joint,j.world_valid
      FROM vantage_dispatch d LEFT JOIN detour_runs r ON d.site=r.site AND d.kind=r.kind AND d.old_trace=r.trace
      LEFT JOIN vantage_runs j ON j.site=d.site AND j.layout=d.layout AND j.kind=d.kind AND j.trace=d.trace;
    CREATE VIEW vantage_timing AS SELECT t.*,r.path FROM vantage_origin t JOIN detour_runs r USING(site,kind,trace);
    CREATE VIEW vantage_model AS SELECT a.*,b.wheel AS baseline_wheel,b.gyro AS baseline_gyro,b.RR AS baseline_rr
      FROM vantage_review_turn a JOIN vantage_review_turn b USING("case",given) WHERE b.slot=0;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(truncated) FROM vantage_runs',(210,0)),
        ('SELECT count(*),count(path),count(old_path),sum(device) FROM vantage_comparison',(240,210,196,0)),
        ('SELECT count(*),sum(scheduled),sum(device) FROM vantage_routes',(8,72,0)),
        ('SELECT count(*) FROM vantage_ticks',(147000,)),
        ('SELECT count(*) FROM vantage_timing',(49,)),('SELECT count(*) FROM vantage_passages',(84,)),
        ('SELECT count(*) FROM vantage_model',(128,)),('SELECT count(*) FROM vantage_review_axes',(2432,)),
        ('SELECT count(*) FROM vantage_dev_loads',(1536,)),('SELECT count(*) FROM vantage_queue',(6132,)),
        ('SELECT count(*) FROM vantage_decisions',(1764,)),('SELECT count(*) FROM vantage_windows',(4196,)),
        ('SELECT count(*) FROM vantage_budget',(88,)),('SELECT count(*) FROM vantage_events',(68470,)),
        ("""SELECT count(*) FROM vantage_runs a JOIN
          (SELECT layout,site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM vantage_ticks GROUP BY 1,2,3) b USING(layout,site,kind)
          WHERE b.ms=a.overlap_ms AND b.h=a.high_ms AND 20*b.n=a.horizon_ms""",(210,))]:
        got=db.execute(sql).fetchone()
        require(got==expected,str([sql,got,expected]))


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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'vantage',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='vantage_'+KEYS[name]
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
              layers=len(used),runs=210,layouts=224)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
