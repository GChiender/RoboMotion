"""Read-only source map plus joined patrol evidence. Local SQLite, no server connection."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='20bb1cfff0a1f669f8b1ce73350f35b14214239bca368d08a9f46aa92346726d'
ROOT=Path('视觉/通道避让01')
KEYS={'核验/任务':'jobs','核验/签收':'steps','核验/时序':'ticks','核验/入区':'entries',
      '核验/点检':'photos','核验/分组':'groups','核验/路线':'routes','核验/调度':'dispatch',
      '核验/配对':'pairs','核验/旧图对照':'prior'}
for group,fields in {
    'wheel':{'组间':'resistance','约束灵敏度':'sensitivity','观测下界':'limits','频带与轮功':'power',
             '开发力矩':'moment','开发指标':'dev','开发逐轴':'dev_axis',
             '复查力矩':'torque','复查指标':'review','复查逐轴':'review_axis'},
    'layout':{'布局':'sites','分段':'edges','拒绝':'denials','通道复核':'lanes'},
    'optic':{'时移':'shift','误差':'errors','逐帧':'frames','错位对照':'timing_control'},
    'fault':{'故障':'faults','时序':'outage'}
}.items():
    for name,key in fields.items():KEYS[group+'/正式/'+name]=key


def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX refuge_key ON refuge_jobs(site,kind);
    CREATE UNIQUE INDEX refuge_tick ON refuge_ticks(site,kind,t);
    CREATE UNIQUE INDEX refuge_entry ON refuge_entries(site,kind,event);
    CREATE VIEW refuge_runs AS SELECT j.*,coalesce(n.label,r.label) AS scene,coalesce(n.family,r.family) AS family,f.path
       FROM refuge_jobs j LEFT JOIN n_sites n USING(site) LEFT JOIN refuge_sites r USING(site)
       JOIN files f ON f.path='视觉/通道避让01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW refuge_cases AS SELECT d.*,r.path,r.result,r.overlap_ms,r.unsigned,r.chord_m,r.optical_consistency
       FROM refuge_dispatch d LEFT JOIN refuge_runs r USING(site,kind,trace);
    CREATE VIEW refuge_comparison AS SELECT p.*,a.path AS before_path,b.path AS after_path
       FROM refuge_pairs p JOIN refuge_runs a ON a.site=p.site AND a.kind='direct_'||p.scenario AND a.trace=p.direct
       LEFT JOIN refuge_runs b ON b.site=p.site AND b.kind='avoid_'||p.scenario AND b.trace=p.detour;
    CREATE VIEW refuge_cross_period AS SELECT a.*,s.path AS prior_path,r.path AS current_path
       FROM refuge_prior a LEFT JOIN sentinel_runs s ON s.site=a.site AND s.kind=a.kind AND s.trace=a.prior
       LEFT JOIN refuge_runs r ON r.site=a.site AND r.kind=a.kind AND r.trace=a.new;
    CREATE VIEW refuge_worlds AS SELECT site,label,family,grid_cm FROM n_sites UNION ALL
       SELECT site,label,family,grid_cm FROM refuge_sites;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(truncated),sum(unsigned),count(scene) FROM refuge_runs',(179,0,3,179)),
        ('SELECT count(*),count(path),sum(started),sum(device) FROM refuge_cases',(280,179,179,0)),
        ('SELECT count(*),count(distinct grid_cm) FROM refuge_worlds',(256,256)),
        ('SELECT count(*),sum(connected),sum(approved) FROM refuge_routes',(32,16,0)),
        ('SELECT count(*),count(after_path) FROM refuge_comparison',(96,48)),
        ('SELECT count(*),count(prior_path),count(current_path) FROM refuge_cross_period',(24,21,3)),
        ('SELECT count(*),sum(signed) FROM refuge_photos',(537,534)),
        ('SELECT count(*) FROM refuge_frames',(1413,)),
        ('SELECT count(*),sum(body_steps) FROM refuge_faults',(4,102000)),
        ('SELECT count(*) FROM refuge_review_axis',(1672,)),
        ("""SELECT count(*) FROM refuge_runs a JOIN
          (SELECT layout,site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM refuge_ticks GROUP BY 1,2,3) b USING(layout,site,kind)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n""",(179,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'refuge',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='refuge_'+KEYS[name]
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
              layers=len(used),runs=179,layouts=256)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
