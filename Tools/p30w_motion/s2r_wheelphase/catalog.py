"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/支撑速度01')
SCOPES=('phase','speed','vision')
KEYS={'复核/工单':'jobs','复核/运动':'track','复核/分组':'groups',
      '物理/逐窗':'pairs','物理/初速':'seeds','延伸/长窗':'long','延伸/摘要':'long_tapes','轮时差/长窗':'delay','轮时差/摘要':'delay_tapes',
      '对照/配对':'comparison','对照/分组':'cohorts','对照/筛查':'screen',
      'vision/正式/停车复核':'vision','vision/正式/分组':'guard','vision/正式/相位扫描':'sweep','vision/正式/触发时刻':'arrival',
      'phase/正式/边沿':'edges','phase/正式/局部重播':'zero','phase/正式/延时敏感性':'sensitivity','phase/正式/切换前':'prior',
      'speed/正式/增量':'velocity','speed/正式/支撑':'support','speed/正式/时序':'clocks'}
def tag_for(name):return 'wheelphase_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX wheelphase_task ON wheelphase_jobs(site,"case");
    CREATE UNIQUE INDEX wheelphase_ts ON wheelphase_track(site,"case",ms);
    CREATE UNIQUE INDEX wheelphase_js ON wheelphase_pairs(clip,grid,b_ns,arm,ms);
    CREATE VIEW wheelphase_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM wheelphase_jobs a JOIN files t
      ON t.path='视觉/支撑速度01/停车/'||a."case"||'/normal/'||a.site||'_stable/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW wheelphase_chain AS SELECT a.*,b.label,b.family,c.would_resume_ms,c.three_ms FROM wheelphase_record a
      JOIN hipphase_jobs b ON a.site=b.site AND b.arm='normal' AND a.trace_sha=b.trace
      JOIN wheelphase_vision c ON a.site=c.site AND a."case"=c."case" AND a.stop_ms=c.stop_ms AND a.reason=c.reason;
    CREATE VIEW wheelphase_paired AS
      SELECT a.clip,a.seed_ns,a.arm,a.skip,a.ms,a.wheel AS original,b.wheel AS lagged,a.hip AS hip_original,b.hip AS hip_lagged
      FROM wheelphase_long a JOIN wheelphase_delay b USING(clip,seed_ns,arm,skip,ms);
    """)
    for name,count in dict(jobs=136,record=136,chain=136,track=39082,pairs=10692,seeds=5346,long=3420,
         paired=3420,delay=3420,vision=714,arrival=136,edges=768,zero=136,comparison=297).items():
        require(db.execute('SELECT count(*) FROM wheelphase_'+name).fetchone()==(count,),name)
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
                           (rel,'wheelphase',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM wheelphase_jobs").fetchone()[0],with_receipts=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=566)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
