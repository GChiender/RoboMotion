"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/动态复核01')
SCOPES=('contact','sync','epoch')
KEYS={'评估/回零后':'overrun','评估/工单':'jobs','评估/回执':'receipts','评估/逐轴':'axes','评估/轨迹':'track',
      '评估/分组':'groups','评估/制动':'braking','评估/识别':'boards','评估/停车统计':'stops',
      'contact/正式/回放':'physics','contact/正式/逐轴':'joints','contact/正式/同窗':'impulses',
      'sync/正式/验证分窗':'source','sync/正式/验证累计':'clock','角差/对照':'residual',
      'epoch/正式/五类物理工单':'review','epoch/正式/读牌复核':'capture','epoch/正式/时差统计':'boundary'}
def tag_for(name):return 'shift_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX shift_task ON shift_jobs(site,mode);
    CREATE UNIQUE INDEX shift_state ON shift_track(site,mode,ms);
    CREATE UNIQUE INDEX shift_motor ON shift_axes(site,mode,axis);
    CREATE UNIQUE INDEX shift_ack ON shift_receipts(site,mode,idx);
    CREATE UNIQUE INDEX shift_stop ON shift_braking(site,mode);
    CREATE VIEW shift_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM shift_jobs a JOIN files t
      ON t.path='视觉/动态复核01/实跑/'||a.site||'_'||a.mode||'/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW shift_crosscheck AS
      SELECT a.*,b.held_ticks,b.next_grant,b.corroborated FROM shift_jobs a JOIN shift_review b
        USING(site,mode,outcome) WHERE a.trace=b.trace_sha AND a.events=b.log_sha;
    CREATE VIEW shift_localization AS
      SELECT j.site,j.family,j.label,j.mode,j.outcome,j.verified,b.reason,b.notice_ms,b.zero_ms,b.sustained_ms,
        b.stop_mm,b.from_trigger_ms,b.from_trigger_mm,b.release_ms
        FROM shift_jobs j JOIN shift_braking b USING(site,mode);
    CREATE VIEW shift_comparison AS
      SELECT a.site,a.event,a.first,a.last,a.arm,a.error,a.elapsed,a.stops,a.resumed,a.verified,
             o.mean AS avg_pair,o.front,o.rear,j.family,j.label
        FROM shift_residual a JOIN shift_source o USING(event,first,last) JOIN shift_jobs j USING(site)
         WHERE j.mode='jitter' AND o.phase='D' AND o.clock='11' AND o.intervals='10' AND o.slide='0';
    """)
    for name,count in [('jobs',240),('axes',3840),('receipts',3546),('record',240),('localization',60),
             ('comparison',102),('crosscheck',150),('physics',624),('joints',9984),('boards',600)]:
        require(db.execute('SELECT count(*) FROM shift_'+name).fetchone()==(count,),name)
    require(db.execute("select count(distinct family),count(distinct site) from shift_jobs").fetchone()==(30,30),'scope')
    require(db.execute("select count(*) from shift_jobs join barrier_jobs using(family)").fetchone()==(0,),'repeat')
def build(o,old,out,digest):
    src = o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==digest,'source integrity')
    files = check(src)
    files[src/'SHA256SUMS'] = digest
    main = ''
    with tempfile.TemporaryDirectory(dir=out) as d:
        part = Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db, db:
            used = set()
            for file,key in sorted(files.items()):
                rel = file.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (rel,'mapshift',file.stat().st_size,key))
                if file.suffix!='.csv':
                    continue
                name = file.relative_to(src).with_suffix('').as_posix().removeprefix(main)
                tag = tag_for(name)
                count,columns = table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',
                               [(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(set(KEYS)<=used and all(any(n.startswith(s+'/正式/') for n in used) for s in SCOPES),'tables incomplete')
            views(db,main)
            require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)], 'integrity')
            result = dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                layers=len(used),missions=db.execute("SELECT count(*) FROM shift_jobs").fetchone()[0],with_queues=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
