"""Read-only source map plus joined patrol evidence. Local SQLite, no server connection."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='83140e48cda20ffaa029f9334374ca79fa3822ae7fa040e737266a3e686dcbc5'
ROOT=Path('视觉/盲口绕行01')
KEYS={'全图/连通性':'layouts','核验/任务':'jobs','核验/签收':'steps','核验/时序':'ticks',
      '核验/点检':'photos','核验/重置':'resets','核验/分组':'groups','核验/路线':'routes','核验/调度':'dispatch',
      'drive/响应搜索':'grid','drive/报告误差':'signals','drive/敏感性':'sensitivity','drive/组间':'scores',
      'drive/转向对照':'turn','drive/转向逐轴':'axes','drive/轴向平衡':'balance',
      'kit/依赖包':'wheels','kit/基础包':'base','kit/安装结果':'installed','kit/缺件':'negative',
      'lead/事件链':'chain','lead/横穿':'passes','lead/分组':'moments'}


def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX detour_key ON detour_jobs(site,kind);
    CREATE UNIQUE INDEX detour_event ON detour_ticks(site,kind,t);
    CREATE UNIQUE INDEX detour_plan ON detour_layouts(site,width_cm);
    CREATE VIEW detour_runs AS SELECT j.*,s.label AS scene,s.family,f.path FROM detour_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path='视觉/盲口绕行01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW detour_comparison AS WITH ref AS (
      SELECT site,kind,trace,path FROM watch_runs WHERE branch='watch' AND kind='clear'
      UNION ALL SELECT site,kind,trace,path FROM watch_shift WHERE branch='match')
      SELECT d.*,r.path AS old_path,j.path,j.still500,j.label FROM detour_dispatch d
      JOIN ref r ON d.site=r.site AND d.condition=r.kind AND d.baseline=r.trace
      LEFT JOIN detour_runs j ON j.site=d.site AND j.branch=d.branch AND j.condition=d.condition AND j.trace=d.trace;
    CREATE VIEW detour_timings AS SELECT c.*,w.path FROM detour_chain c
      JOIN watch_shift w USING(site,kind,branch,trace);
    CREATE VIEW detour_map AS SELECT d.*,s.family,s.label FROM detour_layouts d JOIN n_sites s USING(site,grid_cm);
    """)
    for sql,expected in [
        ('SELECT count(*),sum(strict),sum(joint),sum(signed),sum(steps),sum(truncated) FROM detour_runs',(97,95,16,291,2116,0)),
        ('SELECT count(*),count(path),sum(passed),sum(device) FROM detour_comparison',(104,97,16,0)),
        ('SELECT count(*),sum(same),sum(same_physics) FROM detour_resets',(97,95,96)),
        ('SELECT count(*) FROM detour_ticks',(67900,)),
        ('SELECT count(*),sum(strict) FROM detour_steps',(2116,2116)),
        ('SELECT count(*),sum(signed) FROM detour_photos',(291,291)),
        ('SELECT count(*) FROM detour_timings',(48,)),('SELECT count(*) FROM detour_passes',(96,)),
        ('SELECT count(*) FROM detour_turn',(64,)),('SELECT count(*) FROM detour_axes',(1216,)),
        ('SELECT count(*) FROM detour_balance',(768,)),('SELECT count(*) FROM detour_installed',(53,)),
        ('SELECT count(*),count(distinct grid_cm),count(distinct family),sum(route_exists),sum(simulated) FROM detour_map',(448,224,99,282,0)),
        ("""SELECT count(*) FROM detour_runs a JOIN
          (SELECT site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM detour_ticks GROUP BY 1,2) b USING(site,kind)
          WHERE b.ms=a.overlap_ms AND b.h=a.high_ms AND 20*b.n=a.horizon_ms""",(97,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'detour',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='detour_'+KEYS[name]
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
              layers=len(used),runs=97,layouts=224)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
