"""Cross-check the new joint targets, timing, layout and simulation sources in the local index."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='f45459f9f16543da50e924fd941c38b0d88c43c983aeaf2294fc821d72fb0b9c'
ROOT=Path('视觉/停车响应01')
KEYS={}
SCORES={'减速核验':('approach',9),'切换核验':('handoff',9),'减速复核':('slower',30),'切换复核':('smooth',30),'留图核验':('unseen',112)}
for phase,(prefix,n) in SCORES.items():
    for name,key in zip(['任务','签收','点检','时序','回零','入区'],['jobs','steps','photos','ticks','stops','entries']):
        if n==112 or key!='entries':KEYS[phase+'/'+name]=prefix+'_'+key
for path,cols in {
    '汇总':{'总表':'scored','调度':'dispatch','分组':'groups','配对':'pairs'},
    '地图':{'目录':'atlas','布局':'sites','分段':'segments'},
    'brake/正式':{'分组':'resistance','开发':'grid','排序':'rank','末段':'ends','轮缘与力矩':'slip','逐窗':'windows','逐轴':'axes'},
    'inspect/正式':{'九次复盘':'legacy_review','停车对照':'drift','漂移扫描':'heading','逐拍':'episodes'},
    'change/正式':{'余转':'turns','切换':'switches','干预':'interventions','边沿':'edges','逐轴':'response'},
    'clock/正式':{'候选拍':'reuse','图内复核':'clock_graph','时效':'latency','正对照':'clock_true','边沿':'clock_edge','风险':'risk'},
    'vision/正式':{'任务图':'camera_graph','分段':'alerts','恢复':'reset','故障':'faults','汇总':'camera','逐对':'delivery','逐拍':'fresh'},
    'queue/正式':{'明细':'flat','点检':'receipts'}
}.items():
    for col,key in cols.items():KEYS[path+'/'+col]=key

def views(db):
    for phase,(group,n) in SCORES.items():
        pre='coasting_'+group+'_'
        for key,fields in [('jobs','site,kind,strategy'),('ticks','site,kind,strategy,t')]:
            db.execute(f'CREATE UNIQUE INDEX {pre}{key}_key ON {pre}{key}({fields})')
        sql=f"""SELECT count(*) FROM {pre}jobs a JOIN
          (SELECT site,kind,strategy,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM {pre}ticks GROUP BY 1,2,3) b USING(site,kind,strategy)
           JOIN coasting_scored k USING(site,kind,strategy,trace)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n"""
        require(db.execute(sql).fetchone()==(n,),'time balance '+phase)
    db.executescript("""
    CREATE UNIQUE INDEX coasting_schedule ON coasting_dispatch(site);
    CREATE UNIQUE INDEX coasting_unique_grid ON coasting_atlas(grid_cm);
    CREATE UNIQUE INDEX coasting_arms ON coasting_scored(strategy,site,kind);
    CREATE VIEW coasting_worlds AS SELECT a.* FROM coasting_atlas a JOIN
        (SELECT site,label,family,grid_cm FROM coast_worlds UNION ALL SELECT site,label,family,grid_cm FROM coasting_sites)
        USING(site,label,family,grid_cm) JOIN files f ON f.path=a.source;
    CREATE VIEW coasting_runs AS SELECT j.*,r.label AS scene,r.family,f.path FROM coasting_scored j
       JOIN coasting_worlds r USING(site)
       JOIN files f ON f.path='视觉/停车响应01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW coasting_queue AS SELECT j.*,f.path,f.sha256 FROM coasting_flat j JOIN coasting_worlds w USING(site,family)
       JOIN files f ON f.path='视觉/停车响应01/queue/正式/'||j.source;
    CREATE VIEW coasting_review AS SELECT p.*,a.path AS before_path,b.path AS after_path FROM coasting_pairs p
       JOIN (SELECT site,kind,trace,path FROM coast_runs WHERE strategy='pulse' AND plan!='buffer'
          UNION ALL SELECT site,kind,trace,path FROM coasting_runs WHERE strategy='base') a USING(site,kind)
       JOIN coasting_runs b USING(site,kind,strategy) WHERE a.trace=p.old_trace AND b.trace=p.trace;
    """)
    for sql,expected in [
        ('SELECT count(*),count(distinct family),count(distinct grid_cm) FROM coasting_worlds',(352,107,352)),
        ('SELECT count(*),sum(device),count(scene) FROM coasting_runs',(190,0,190)),
        ('SELECT count(*),sum(device) FROM coasting_dispatch',(32,0)),
        ('SELECT count(*) FROM coasting_review',(134,)),
        ('SELECT count(*) FROM coasting_switches',(8,)),
        ('SELECT count(*),sum(device),sum(authorized) FROM coasting_queue',(64,0,0)),
        ('SELECT count(*) FROM coasting_receipts',(96,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'coasting',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='coasting_'+KEYS[name]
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
              layers=len(used),runs=190,pairs=134,se2=64,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
