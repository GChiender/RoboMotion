"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/坡度与遮挡01')
SCOPES=('turn','clock','mask')
KEYS={'巡检/工单':'jobs','巡检/制动':'stops','巡检/扫描':'scan',
      '物理/逐窗':'pairs','物理/摘要':'seeds','对照/分组':'cohorts','对照/逐轴':'axes','对照/初筛':'gate','对照/时序':'timing',
      '早场/逐窗':'early','早场/轨迹':'tapes','早场/动作':'clips','指令/模式':'mode','指令/连续':'policy',
      '同起点/重置':'swap','同起点/输出':'command','turn/正式/分组':'turn','turn/正式/失配':'drift','turn/正式/逐窗':'twindows',
      'mask/正式/机位':'mount','mask/正式/逐束':'rays','clock/正式/轴窗':'edges','clock/正式/双订阅':'arrival','clock/正式/固定保持':'hold'}
def tag_for(name):return 'floorframe_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX floorframe_task ON floorframe_jobs(site,"case");
    CREATE UNIQUE INDEX floorframe_ts ON floorframe_scan(site,"case",ms);
    CREATE UNIQUE INDEX floorframe_js ON floorframe_pairs(clip,seed_ns,arm,ms);
    CREATE UNIQUE INDEX floorframe_es ON floorframe_early(clip,"window",shift,seed_ns,arm,ms);
    CREATE VIEW floorframe_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM floorframe_jobs a JOIN files t
      ON t.path='视觉/坡度与遮挡01/巡检/'||a."case"||'/normal/'||a.site||'_stable/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW floorframe_chain AS SELECT a.*,b.label,b.family,c.world_ms,c.confirm_ms,c.min_m,c.peak_mm
      FROM floorframe_record a JOIN hipphase_jobs b ON a.site=b.site AND b.arm='normal'
      LEFT JOIN floorframe_stops c ON a.site=c.site AND a."case"=c."case";
    CREATE VIEW floorframe_fault AS SELECT a.site,a."case",a.reason,a.stop_ms,b.ms AS delivered,b.sensor_ms,b.occupied,b.blind,b.lost
      FROM floorframe_jobs a JOIN floorframe_scan b ON a.site=b.site AND a."case"=b."case" AND a.stop_ms=b.ms+40;
    CREATE VIEW floorframe_aligned AS
      SELECT a.shift,a.clip,a.seed_ns,a.ms,a.arm,a.hip,a.wheel,a.tilt,b.hip AS prior_hip,b.wheel AS prior_wheel,b.tilt AS prior_tilt
      FROM floorframe_pairs a JOIN floorframe_pairs b USING(clip,seed_ns,ms) WHERE b.arm='half';
    CREATE VIEW floorframe_intervention AS
      SELECT a.clip,a.ms,a.hip AS measured_mit_hip,b.hip AS simulated_mit_hip,a.wheel AS measured_mit_wheel,
             b.wheel AS simulated_mit_wheel,c.hip_q,c.wheel_v,c.mode_mismatch_ms FROM floorframe_swap a
      JOIN floorframe_swap b USING(clip,ms) JOIN floorframe_command c USING(clip,ms) WHERE a.arm='raw' AND b.arm='pred';
    """)
    for name,count in dict(jobs=204,record=204,chain=204,scan=223602,stops=170,fault=170,pairs=21120,seeds=5280,
         early=5634,tapes=1476,aligned=21120,intervention=12,twindows=13056,mode=204,rays=48960).items():
        require(db.execute('SELECT count(*) FROM floorframe_'+name).fetchone()==(count,),name)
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
                           (rel,'floorframe',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM floorframe_record").fetchone()[0],with_receipts=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=566)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
