"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/巡检时序01')
SCOPES=('load','gpu','spin','ray')
KEYS={'三十/执行':'high','十五/执行':'half','候选/执行':'v10','三十/重复':'repeat','候选/横穿':'crossing',
      '三十/到站':'high_visits','十五/到站':'half_visits','候选/到站':'visits','调度/摘要':'jobs',
      '时序/扫查':'grid','时序/相移':'jitter','时序/候选':'ticks','上界/最慢耗时':'worst',
      'load/正式/分窗':'mass','load/正式/逐轴':'axes','spin/正式/逐帧':'turn',
      'gpu/正式/逐对':'gpu','ray/正式/帧对':'flow'}
def tag_for(name):return 'rate_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX rate_pair ON rate_ticks(seq);
    CREATE UNIQUE INDEX rate_per_site ON rate_v10(site);
    CREATE UNIQUE INDEX rate_sequence ON rate_turn(camera,seq);
    CREATE UNIQUE INDEX rate_pic ON rate_flow(camera,seq);
    CREATE VIEW rate_map AS SELECT c.site,g.label,g.family,c.mode,
        a.reason AS reason30,b.reason AS reason15,c.reason AS reason_v10,
        a.qualified AS ok30,b.qualified AS ok15,c.qualified AS ok_v10,
        a.visits AS confirmed30,a.pending_capture AS pending30,c.visits,c.pending_capture,
        c.home_mm,c.home_deg,c.end_ms,c.max_age_ms,c.checked,c.stop_ms,
        f.gap_mm,f.body_before_ms,f.body_overlap_raw_ms,x.path AS source
      FROM rate_v10 c JOIN rate_high a USING(site) JOIN rate_half b USING(site)
      JOIN gap_layouts g ON g.site=c.site AND g.shape=c.shape_sha256
      LEFT JOIN rate_crossing f ON f.site=c.site
      JOIN files x ON x.path='{prefix}/代入/试验/pauseC/4/ok/'||c.site||'/'||c.source AND x.sha256=c.trace
      WHERE c.shape_sha256=a.shape_sha256 AND c.shape_sha256=b.shape_sha256 AND c.route_sha=a.route_sha AND c.route_sha=b.route_sha;
    CREATE VIEW rate_camera AS SELECT a.camera,a.seq,a.next_seq,a.supported,a.matches,a.common,
        a.old_med,a.yaw_med,a.full_med,a.predict20_med,t.age_ns,t.finish_deg,t.dq_deg,
        t.telemetry_faults,t.imu_gap,t.error20_deg,t.miss
      FROM rate_flow a JOIN rate_turn t ON a.camera=t.camera AND a.seq=t.seq;
    """)
    for name,target in [('rate_map',32),('rate_ticks',8073),('rate_grid',279),('rate_camera',789),('rate_turn',10602),
                         ('rate_jitter',3456),('rate_jobs',33),('rate_gpu',2336),('rate_high',32),('rate_half',32),('rate_v10',32)]:
        require(db.execute('SELECT count(*) FROM '+name).fetchone()==(target,),name)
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
                           (rel,'rate',file.stat().st_size,key))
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
                layers=len(used),missions=96,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
