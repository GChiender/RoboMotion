"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/首帧与冗余01')
SCOPES=('long','phase','redundant')
KEYS={'实跑/工单':'missions','实跑/制动':'brakes',
 'redundant/正式/工单':'jobs','redundant/正式/制动':'stops','redundant/正式/分组':'cases',
 'redundant/正式/压力分组':'stress','redundant/正式/压力':'loss',
 'phase/正式/逐拍':'ticks','phase/正式/界限':'bounds','phase/正式/整组':'segments','phase/正式/时序':'time',
 'long/正式/汇总':'turn','long/正式/先后':'early','long/正式/触地':'touch',
 '观测/按组':'groups','观测/逐拍':'base','观测/逐轴':'axes','观测/时序':'grid','观测/观测':'observed',
 '共时/时标':'shared','共时/逐拍':'common','记忆/预热':'warm','记忆/反事实':'swap','记忆/逐拍':'warmup',
 '闭环/比较':'pairs','闭环/轨迹':'motion','闭环/切入':'seeds','闭环/输出':'running',
 '跨段/行走':'transfer','跨段/逐拍':'cross','余量/逐拍':'test','余量/区间':'ranges','余量/余量':'sweep',
 '二拍/时差':'age','二拍/反馈':'samples','二拍/通道':'factor','二拍/轨迹':'sensitivity'}
def tag_for(name):return 'firstdiv_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX firstdiv_task ON firstdiv_jobs(site,"case");
    CREATE UNIQUE INDEX firstdiv_ts ON firstdiv_test(clip,guard,n);
    CREATE UNIQUE INDEX firstdiv_tw ON firstdiv_motion(clip,origin,arm,ms);
    CREATE VIEW firstdiv_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM firstdiv_jobs a JOIN files t
      ON t.path='视觉/首帧与冗余01/实跑/'||a."case"||'/normal/'||a.site||'_stable/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW firstdiv_chain AS SELECT a.*,b.label,b.family,c.world_ms,c.confirm_ms,c.min_m,c.peak_mm
      FROM firstdiv_record a JOIN hipphase_jobs b ON a.site=b.site AND b.arm='normal'
      LEFT JOIN firstdiv_stops c ON a.site=c.site AND a."case"=c."case";
    CREATE VIEW firstdiv_conditions AS
      SELECT a.clip,a.n,a.mit,a.hit as prior,b.hit as period,a.joint as old_joint,b.joint,a.imu as old_imu,b.imu,
      b.cut,b.previous,b.hip,b.wheel FROM firstdiv_test a JOIN firstdiv_test b USING(clip,n,mit)
      WHERE a.guard=1450 AND b.guard=2000;
    CREATE VIEW firstdiv_controls AS
      SELECT a.clip,a.ms,a.hip as measured_hip,b.hip as local_hip,c.hip as long_hip,a.wheel as measured_wheel,
        b.wheel as local_wheel,c.wheel as long_wheel,b.gyro,b.tilt
      FROM firstdiv_motion a JOIN firstdiv_motion b USING(clip,origin,ms,initial)
       JOIN firstdiv_motion c USING(clip,origin,ms,initial)
      WHERE a.origin='causal' AND a.arm='raw' AND b.arm='sampled' AND c.arm='continuous';
    CREATE VIEW firstdiv_recovery AS SELECT b.site,b.family,b."case",b.legacy_case,a.outcome AS original,
      b.outcome,b.reason,b.world_ms,b.peak_mm FROM firstdiv_chain b
      JOIN floorframe_chain a ON b.site=a.site AND b.legacy_case=a."case";
    """)
    for name,count in dict(jobs=272,record=272,chain=272,stops=204,brakes=204,motion=160,
        test=2250,conditions=1125,controls=16,ranges=9,running=192,factor=128,ticks=5778).items():
        require(db.execute('SELECT count(*) FROM firstdiv_'+name).fetchone()==(count,),name)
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
                           (rel,'firstdiv',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM firstdiv_record").fetchone()[0],with_receipts=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=566)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
