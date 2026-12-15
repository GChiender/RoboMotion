"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/轮缘偏差01')
SCOPES=('phase','geometry','vision')
KEYS={'复核/工单':'jobs','复核/运动':'track','复核/分组':'groups',
      '物理/逐窗':'pairs','物理/摘要':'seeds','物理/前缀':'fit',
      '对照/分组':'cohorts','对照/各轴':'axes','对照/初筛':'gate',
      '缩放/逐窗':'shrink','缩放/摘要':'tapes','缩放/分组':'grid','缩放/初筛':'screen','缩放/各轴':'limits',
      '测距/工况':'range','测距/制动':'upper','低障/工况':'low','低障/制动':'lower',
      'vision/正式/工况':'vision','vision/正式/触发时刻':'arrival','vision/正式/时相压力':'pulse','vision/正式/空间压力':'thin',
      'phase/正式/切点':'phase','phase/正式/分段':'phase_detail','geometry/正式/高差':'height'}
def tag_for(name):return 'contactbias_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX contactbias_task ON contactbias_jobs(site,"case");
    CREATE UNIQUE INDEX contactbias_ts ON contactbias_track(site,"case",ms);
    CREATE UNIQUE INDEX contactbias_js ON contactbias_pairs(clip,seed_ns,arm,ms);
    CREATE UNIQUE INDEX contactbias_cut ON contactbias_shrink(clip,seed_ns,arm,ms);
    CREATE VIEW contactbias_dispatch AS
      SELECT '停车' AS branch,site,"case",trace,log,rgb,receipt,'no_anchor' AS outcome FROM contactbias_jobs
      UNION ALL SELECT '测距',site,"case",trace,log,rgb,receipt,outcome FROM contactbias_range
      UNION ALL SELECT '低障',site,"case",trace,log,rgb,receipt,outcome FROM contactbias_low;
    CREATE VIEW contactbias_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM contactbias_dispatch a JOIN files t
      ON t.path='视觉/轮缘偏差01/'||a.branch||'/'||a."case"||'/normal/'||a.site||'_stable/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW contactbias_chain AS SELECT a.*,b.label,b.family FROM contactbias_record a
      JOIN hipphase_jobs b ON a.site=b.site AND b.arm='normal';
    CREATE VIEW contactbias_paired AS
      SELECT a.site,a.world_ms AS high_ms,b.world_ms AS low_ms,a.min_m AS high_m,b.min_m AS low_m
      FROM contactbias_upper a JOIN contactbias_lower b USING(site);
    CREATE VIEW contactbias_aligned AS
      SELECT a.shift,a.clip,a.seed_ns,a.ms,a.arm,a.hip,a.wheel,a.tilt,b.hip AS prior_hip,b.wheel AS prior_wheel,b.tilt AS prior_tilt
      FROM contactbias_shrink a JOIN contactbias_shrink b USING(clip,seed_ns,ms) WHERE b.arm='gap120';
    """)
    for name,count in dict(jobs=136,record=272,chain=272,track=38960,pairs=4560,seeds=1140,fit=4,
         paired=34,shrink=22880,aligned=22880,tapes=5720,vision=7378,arrival=170,phase=440,pulse=13600,thin=3400).items():
        require(db.execute('SELECT count(*) FROM contactbias_'+name).fetchone()==(count,),name)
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
                           (rel,'contactbias',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM contactbias_record").fetchone()[0],with_receipts=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=566)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
