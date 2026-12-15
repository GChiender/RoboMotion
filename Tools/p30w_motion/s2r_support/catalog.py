"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/姿态闭环01')
SCOPES=('short','contact','torque','output')
KEYS={'信号/试验':'inputs','信号/逐轴':'axes','前史/修正信号':'revised','前史/修正逐轴':'new_axes',
    '对比/D轴差':'axis_delta','整段/更新':'ticks','整段/条件':'summary','前史/手柄':'gamepad',
    'contact/正式/分窗':'load','short/正式/窗口':'short','torque/正式/逐轴':'effort','output/正式/对照':'autonomous'}
def tag_for(name):
    return 'spt_'+KEYS.get(name,'file_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX spt_key ON spt_inputs(clip,mask);
    CREATE UNIQUE INDEX spt_tick ON spt_ticks(clip,joint_us,imu_us,tick);
    CREATE VIEW spt_signals AS
      SELECT 'base' AS sampling,clip,mask,logged,updates,matches,peak_deg,first_s,history FROM spt_inputs
      UNION ALL SELECT 'revised',clip,mask,logged,updates,matches,peak_deg,first_s,history FROM spt_revised;
    CREATE VIEW spt_response AS
      SELECT s.*,a.axis,a.unit,a.rmse,a.first_400ms FROM spt_signals s JOIN
        (SELECT 'base' AS sampling,* FROM spt_axes UNION ALL SELECT 'revised',* FROM spt_new_axes) a
         USING(sampling,clip,mask);
    CREATE VIEW spt_missing AS SELECT * FROM spt_ticks WHERE joint_us=1450 AND hit=0 AND strict=1;
    """)
    for sql,target in [('count(*) FROM gap_stop',128),('count(*) FROM spt_response',4096),
        ('count(*) FROM spt_ticks',12516),('count(*) FROM spt_missing WHERE clip="D12"',41),
        ('count(*) FROM spt_axis_delta WHERE difference>0',14),('count(*) FROM spt_short',2250),
        ('count(*) FROM spt_autonomous',3240)]:
        require(db.execute('SELECT '+sql).fetchone()==(target,),sql)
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
                           (rel,'support',file.stat().st_size,key))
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
                layers=len(used),branches=256,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
