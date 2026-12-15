"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/制动复核01')
SCOPES=('real','pair','clock')
KEYS={'评估/工单':'jobs','评估/回执':'receipts','评估/逐轴':'axes','评估/轨迹':'track','评估/停车':'fault',
      '评估/分组':'groups','评估/读牌':'boards','制动/配对':'paired','制动/时序':'states','制动/支撑':'wheels',
      '制动/逐轴':'joints','制动/分组':'summary','整段/实测对照':'rollout','整段/分轴':'rmse','整段/整段':'cohorts',
      'real/正式/事件':'real','real/正式/对照':'tape','real/正式/二次峰':'surge','real/正式/命令':'command',
      'pair/正式/到达配对':'camera','pair/正式/前推':'propagate','clock/正式/异步复核':'async','clock/正式/延迟汇总':'delay'}
def tag_for(name):return 'rebound_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX rebound_task ON rebound_jobs(site,arm);
    CREATE UNIQUE INDEX rebound_ts ON rebound_states(site,mode,arm,ms);
    CREATE UNIQUE INDEX rebound_leg ON rebound_rmse(clip,arm,signal,axis);
    CREATE VIEW rebound_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM rebound_jobs a JOIN files t
      ON t.path='视觉/制动复核01/航向/'||a.arm||'/'||a.site||'_'||a.mode||'/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW rebound_history AS
      SELECT a.*,b.trigger,b.request,b.zero_ms,b.sustained_ms,b.stop_mm,b.from_trigger_mm
      FROM rebound_paired a JOIN shift_braking b USING(site,mode);
    CREATE VIEW rebound_validation AS
      SELECT r.*,t.brake_ms,t.brake,t.real_at,t.forecast
      FROM rebound_rollout r JOIN rebound_real t USING(clip,session,kind);
    """)
    for name,count in dict(jobs=120,record=120,axes=1920,receipts=1792,track=63281,history=240,validation=48,
        rmse=1488,paired=240,states=28800,wheels=960,joints=3840,real=12,tape=84,fault=90).items():
        require(db.execute('SELECT count(*) FROM rebound_'+name).fetchone()==(count,),name)
    require(db.execute('select count(distinct family),count(distinct site) from rebound_jobs').fetchone()==(30,30),'scope')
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
                           (rel,'rebound',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM rebound_jobs").fetchone()[0],with_bias=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
