"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/横移相位01')
SCOPES=('gait','plant','frame','guard')
KEYS={'评估/工单':'jobs','评估/回执':'receipts','评估/逐轴':'axes','评估/轨迹':'track',
      '评估/分组':'groups','评估/读牌':'boards','评估/送达':'received',
      '分析/逐轴':'joints','分析/动作':'action','分析/分组':'cohorts','分析/轨迹':'walk','分析/时钟':'clock','分析/因子':'factors',
      'frame/正式/复核时差':'timing','frame/正式/逐轮':'review','plant/正式/逐窗':'windows','plant/正式/错相逐窗':'offset',
      'guard/正式/条件汇总':'guard','guard/正式/逐毫秒':'sweep','gait/正式/逐周期':'cycles','gait/正式/相位诊断':'phase'}
KEYS.update({'新场评估/'+k[3:]:'new_'+v for k,v in list(KEYS.items()) if k.startswith('评估/')})
def tag_for(name):return 'hipphase_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX hipphase_task ON hipphase_jobs(site,arm);
    CREATE UNIQUE INDEX hipphase_ts ON hipphase_track(site,arm,ms);
    CREATE UNIQUE INDEX hipphase_js ON hipphase_joints(clip,arm,phase,axis);
    CREATE VIEW hipphase_record AS
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM hipphase_jobs a JOIN files t
      ON t.path='视觉/横移相位01/巡检/'||a.arm||'/'||a.site||'_'||a.mode||'/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW hipphase_all_jobs AS SELECT * FROM hipphase_record UNION ALL
      SELECT a.*,t.bytes,t.sha256 AS sealed FROM hipphase_new_jobs a JOIN files t
      ON t.path='视觉/横移相位01/新场/'||a.arm||'/'||a.site||'_'||a.mode||'/trace.npz' AND t.sha256=a.trace;
    CREATE VIEW hipphase_lateral AS
      SELECT a.clip,a.phase,a.hip AS original,b.hip AS calibrated,b.hip-a.hip AS difference,a.gyro AS gyro_original,
             b.gyro AS gyro_calibrated FROM hipphase_action a JOIN hipphase_action b USING(clip,phase)
      WHERE a.kind='lateral' AND a.arm='m00' AND b.arm='both_age';
    CREATE VIEW hipphase_ledger AS
      SELECT a.*,b.delay_ms,b.family,b.outcome FROM hipphase_received a JOIN hipphase_jobs b USING(site,arm);
    """)
    for name,count in dict(all_jobs=272,new_jobs=68,new_axes=1088,jobs=204,record=204,axes=3264,joints=22800,action=1200,clock=180,lateral=20,cycles=192).items():
        require(db.execute('SELECT count(*) FROM hipphase_'+name).fetchone()==(count,),name)
    require(db.execute('select count(distinct family),count(distinct site) from hipphase_jobs').fetchone()==(33,34),'scope')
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
                           (rel,'hipphase',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM hipphase_all_jobs").fetchone()[0],with_receipts=sum(f.name=='trace.npz' for f in files),new_layouts=34,layouts=566)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
