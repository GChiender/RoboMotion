"""Restore only against the exact prior version. Join both simulation layers to primary evidence."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='5f95944cf8de89fe18491c1256cfa0ef95a8b50ad673a28581d0a540a1d63f06'
ROOT=Path('视觉/盲区前停01')
KEYS={'初态/起始':'seed'}
SCORES={'前停核验':('wait',28),'分段核验':('split',28),'异时核验':('cross',100)}
for phase,(prefix,n) in SCORES.items():
    for name,key in zip(['任务','签收','点检','时序','入区'],['jobs','steps','photos','ticks','entries']):
        KEYS[phase+'/'+name]=prefix+'_'+key
for path,cols in {
    '汇总':{'总表':'scored','调度':'dispatch','分组':'groups','配对':'pairs','延时':'clocks'},
    'phase/正式':{'停车':'stops','初态':'initial','汇总':'boundary','触发':'switches','轮位':'wheels','逐轴':'axes'},
    'last/正式':{'输入':'actor','重算':'inference','时相':'phase','汇总':'last'},
    'optic/正式':{'停后窗口':'quiet','分段':'samples','故障':'faults','标注帧':'labeled','逐对':'frames'},
    'link/正式':{'明细':'flat','失联':'disconnect','点检':'receipts'},
    'reconcile/正式':{'复核':'progress','拒绝':'refused'}
}.items():
    for col,key in cols.items():KEYS[path+'/'+col]=key

def views(db):
    for phase,(group,n) in SCORES.items():
        pre='lookahead_'+group+'_'
        for key,fields in [('jobs','batch,site,kind'),('ticks','batch,site,kind,t')]:
            db.execute(f'CREATE UNIQUE INDEX {pre}{key}_key ON {pre}{key}({fields})')
        sql=f"""SELECT count(*) FROM {pre}jobs a JOIN
          (SELECT batch,site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,sum(upstream_overlap) u,count(*) n
            FROM {pre}ticks GROUP BY 1,2,3) b USING(batch,site,kind)
           JOIN lookahead_scored k USING(batch,site,kind,strategy,trace)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.upstream_ms=b.u AND a.horizon_ms=20*b.n"""
        require(db.execute(sql).fetchone()==(n,),'time balance '+phase)
    db.executescript("""
    CREATE UNIQUE INDEX lookahead_schedule ON lookahead_dispatch(site);
    CREATE UNIQUE INDEX lookahead_arm ON lookahead_scored(strategy,batch,site,kind);
    CREATE VIEW lookahead_runs AS SELECT j.*,w.label,w.family,f.path FROM lookahead_scored j
       JOIN coasting_worlds w USING(site)
       JOIN files f ON f.path='视觉/盲区前停01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW lookahead_queue AS SELECT j.*,f.path,f.sha256 FROM lookahead_flat j JOIN coasting_worlds w USING(site,family)
       JOIN files f ON f.path='视觉/盲区前停01/link/正式/'||j.source;
    CREATE VIEW lookahead_ledger AS SELECT q.site,q."case",q.path,q.stop_ms,p.expected_cursor,p.expected_pending,p.final_pending
       FROM lookahead_queue q JOIN lookahead_progress p USING(site,"case")
       WHERE q.status=p.status AND p.status='REVIEW' AND p.expected_cursor=p.final_cursor
            AND p.expected_pending=p.final_pending;
    CREATE VIEW lookahead_comparison AS SELECT p.*,a.path AS before_path,b.path AS after_path FROM lookahead_pairs p
       JOIN (SELECT site,kind,trace,path FROM coasting_runs WHERE strategy='base'
          UNION ALL SELECT site,kind,trace,path FROM lookahead_runs) a USING(site,kind)
       JOIN lookahead_runs b USING(site,kind)
       WHERE a.path=p.prior_path AND b.path=p.current_path AND a.trace=p.old_trace AND b.trace=p.trace;
    """)
    for sql,expected in [
        ('SELECT count(*),sum(device) FROM lookahead_runs',(156,0)),
        ('SELECT count(*),sum(device) FROM lookahead_dispatch',(4,0)),
        ('SELECT count(*) FROM lookahead_comparison',(148,)),
        ('SELECT count(*) FROM lookahead_ledger',(96,)),
        ('SELECT count(*) FROM lookahead_refused',(288,)),
        ('SELECT count(*) FROM lookahead_switches',(56,)),
        ('SELECT count(*) FROM lookahead_frames',(5301,)),
        ('SELECT count(*) FROM lookahead_last',(8,)),
        ('SELECT count(*),sum(device),sum(authorized) FROM lookahead_queue',(128,0,0)),
        ('SELECT count(*) FROM lookahead_receipts',(288,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'lookahead',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='lookahead_'+KEYS[name]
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
              layers=len(used),runs=156,pairs=148,se2=128,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
