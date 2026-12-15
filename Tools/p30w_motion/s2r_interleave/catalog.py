"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/双摄交错01')
SCOPES=('overlap','plane','repeat','switch')
KEYS={'评估10/执行':'slow','评估15/执行':'fast','评估15/到站':'visit','评估10/横穿':'alert','评估15/横穿':'crossing',
      '调度/摘要':'jobs','调度/排班':'schedule','时序/概览':'clock','时序/相移':'shift','时序/控制':'phase',
      '时序/overlap15':'short','长测/长测':'gpu','长测/交接':'long',
      'overlap/正式/逐对':'pair','plane/正式/连续':'continuous','plane/正式/连续逐轴':'axis',
      'repeat/正式/量化':'quantized','switch/正式/回零':'reset','switch/正式/合计':'rotation','长测/分段':'window','长测/开销':'cause','长测/停图':'repeat'}
def tag_for(name):return 'inter_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX inter_order ON inter_long(seq);
    CREATE UNIQUE INDEX inter_index ON inter_gpu("index");
    CREATE UNIQUE INDEX inter_site ON inter_fast(site);
    CREATE VIEW inter_map AS SELECT c.site,g.label,g.family,c.mode,
        a.reason AS reason10,c.reason AS reason15,a.qualified AS ok10,c.qualified AS ok15,
        a.fault_ms,a.zero_ms,a.quiet_ms,a.travel_mm,c.visits,c.pending_capture,
        c.home_mm,c.home_deg,c.end_ms,c.max_age_ms,c.checked,c.stop_ms,
        f.gap_mm,f.body_before_ms,f.body_overlap_raw_ms,x.path AS source
      FROM inter_fast c JOIN inter_slow a USING(site)
      JOIN gap_layouts g ON g.site=c.site AND g.shape=c.shape_sha256
      LEFT JOIN inter_crossing f ON f.site=c.site
      JOIN files x ON x.path='{prefix}/实跑15/试验/pauseC/4/ok/'||c.site||'/'||c.source AND x.sha256=c.trace
      WHERE c.shape_sha256=a.shape_sha256 AND c.route_sha=a.route_sha;
    CREATE VIEW inter_delay AS SELECT a.seq,a.measure_seq,a.front_ns,a.rx_ns,a.latency_ns,
        a.service_ns,a.wait_ns,a.deadline_ns,a.commit_ns,a.slack_ns,a.late,b.latency_ns AS short_ns,
        b.late AS short_late,a.crops,a.slot
      FROM inter_long a JOIN inter_short b ON a.seq=b.seq AND a.rx_ns=b.rx_ns
      JOIN inter_gpu r ON a.seq=r."index"+7 AND a.measure_seq=r.seq AND r.due_latency_ns=a.latency_ns;
    """)
    for name,count in [('map',32),('delay',8074),('shift',2304),('phase',80),('schedule',300),('jobs',40),
                    ('pair',3504),('gpu',8082),('slow',32),('fast',32),('quantized',28)]:
        require(db.execute('SELECT count(*) FROM inter_'+name).fetchone()==(count,),name)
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
                           (rel,'interleave',file.stat().st_size,key))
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
                layers=len(used),missions=64,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
