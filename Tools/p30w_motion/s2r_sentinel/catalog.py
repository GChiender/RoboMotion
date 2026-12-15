"""Read-only source map plus joined patrol evidence. Local SQLite, no server connection."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='f78e40058d5ae74535871b4815a338c22f99ca8802c25fe310aa8b8d4cada245'
ROOT=Path('视觉/提前观测01')
KEYS={'核验/任务':'jobs','核验/签收':'steps','核验/时序':'ticks','核验/入区':'entries',
      '核验/点检':'photos','核验/分组':'groups','核验/路线':'routes','核验/调度':'dispatch',
      '核验/两侧':'sides','phase/共同约束':'bounds','phase/分轴':'axes','phase/前史':'history',
      'phase/指令敏感性':'lag','phase/连续区间':'intervals','camera/双路相位':'pairs',
      'camera/统计':'stats','camera/逐帧':'images','sight/候位':'budget','sight/原路线':'geometry','sight/避让':'avoid'}


def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX sentinel_key ON sentinel_jobs(layout,site,kind);
    CREATE UNIQUE INDEX sentinel_tick ON sentinel_ticks(layout,site,kind,t);
    CREATE UNIQUE INDEX sentinel_entry ON sentinel_entries(layout,site,kind,event);
    CREATE VIEW sentinel_runs AS SELECT j.*,s.label AS scene,s.family,f.path FROM sentinel_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path=(CASE WHEN j.layout='base'
       THEN '视觉/绕行观察01/' ELSE '视觉/提前观测01/' END)||j.source AND f.sha256=j.trace;
    CREATE VIEW sentinel_cases AS SELECT d.*,r.path,r.reason,r.accepted,r.reserve_ms,r.overlap_ms,r.early_ms
      FROM sentinel_dispatch d LEFT JOIN sentinel_runs r ON r.layout='new'
      AND d.site=r.site AND d.kind=r.kind AND d.trace=r.trace;
    CREATE VIEW sentinel_pairs_audit AS SELECT a.*,b.delay_ns AS left_ns,c.delay_ns AS right_ns
      FROM sentinel_pairs a JOIN sentinel_images b USING(sequence) JOIN sentinel_images c USING(sequence)
      WHERE b.camera='video0' AND c.camera='video2';
    CREATE VIEW sentinel_route_risk AS SELECT a.*,b.from_side,b.wide_margin_ms,b.screen_ms FROM sentinel_sides a
      JOIN sentinel_budget b ON b."case"='避让' AND b.site=a.site
      AND b.from_side=CASE WHEN a.side='plus' THEN '右' ELSE '左' END;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(truncated) FROM sentinel_runs',(152,0)),
        ('SELECT count(*),count(path),sum(started),sum(device) FROM sentinel_cases',(184,161,131,0)),
        ('SELECT count(*),sum(connected),sum(device) FROM sentinel_routes',(8,7,0)),
        ('SELECT count(*) FROM sentinel_route_risk',(16,)),
        ('SELECT count(*) FROM sentinel_pairs_audit',(5301,)),
        ('SELECT count(*) FROM sentinel_geometry',(448,)),
        ('SELECT count(*) FROM sentinel_intervals',(2048,)),
        ('SELECT count(*) FROM sentinel_axes',(38,)),
        ("""SELECT count(*) FROM sentinel_runs a JOIN
          (SELECT layout,site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM sentinel_ticks GROUP BY 1,2,3) b USING(layout,site,kind)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n""",(152,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'sentinel',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='sentinel_'+KEYS[name]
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
              layers=len(used),runs=152,layouts=224)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
