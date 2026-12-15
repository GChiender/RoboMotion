"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/持续时钟01')
SCOPES=('coast','brake','tiles')
KEYS={'评估history/执行':'prior','评估isolated/执行':'recent','调度/摘要':'jobs','调度/排班':'plan',
      '处理/交接':'timing','实测/整场':'gpu','处理/长测':'runs','处理/对照':'factor','处理/短窗':'short',
      '处理/相位':'phase','处理/分段':'parts','处理/超期':'lapses','实测/资源':'resource','争用/对照':'reserve','争用/逐对':'window',
      '起点/回放':'seeds','起点/关节':'axes','起点/转角':'angle','起点/合计':'summary','起点/选型':'search',
      'coast/正式/动作':'pulses','coast/正式/自动':'trials','brake/正式/逐轴':'brake','tiles/正式/配对':'tiles',
      'tiles/正式/追加明细':'extra','tiles/正式/时标':'lag'}
def tag_for(name):return 'iso_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX iso_pair ON iso_timing(source,seq);
    CREATE UNIQUE INDEX iso_index ON iso_gpu("index");
    CREATE UNIQUE INDEX iso_room ON iso_recent(site);
    CREATE VIEW iso_map AS SELECT c.site,g.label,g.family,c.mode,g.ok15 AS short15,
       p.reason AS old_reason,p.fault_ms AS old_ms,c.reason,c.qualified,c.visits,c.pending_capture,
       c.home_mm,c.home_deg,c.end_ms,c.fault_ms,c.travel_mm,c.quiet_ms,c.zero_ms,
       c.cross_covered,c.axes,c.checked,c.pre_vx,c.pre_vy,c.pre_wz,c.revoked,x.path AS source
       FROM iso_recent c JOIN iso_prior p USING(site) JOIN inter_map g ON g.site=c.site
       JOIN files x ON x.path='{prefix}/实跑isolated/试验/pauseC/4/ok/'||c.site||'/'||c.source AND x.sha256=c.trace
       WHERE p.shape_sha256=c.shape_sha256 AND p.route_sha=c.route_sha;
    CREATE VIEW iso_delay AS SELECT t.seq,t.measure_seq,t.rx_ns,t.service_ns,t.wait_ns,t.latency_ns,
       t.late,t.cause,t.slack_ns,t.phases_late,t.changes,p.latency_ns AS old_ns,p.late AS old_late
       FROM iso_timing t JOIN iso_timing p ON p.seq=t.seq AND p.rx_ns=t.rx_ns AND p.measure_seq=t.measure_seq
       JOIN iso_gpu g ON g."index"=t.seq-7 AND g.seq=t.measure_seq AND g.due_latency_ns=t.latency_ns
       WHERE t.source='fresh' AND p.source='baseline';
    CREATE VIEW iso_motion AS SELECT s.*,p.delay_ms,p.trial,t.status AS trial_status
       FROM iso_seeds s JOIN iso_pulses p ON s.key=p.key AND s.hold=p.hold
       LEFT JOIN iso_trials t ON p.trial=t.trial;
    """)
    for name,count in [('map',32),('delay',8074),('short',3072),('phase',40),('plan',300),('jobs',40),
        ('gpu',8082),('factor',8),('prior',32),('recent',32),('motion',104),('axes',1664),('pulses',24)]:
        require(db.execute('SELECT count(*) FROM iso_'+name).fetchone()==(count,),name)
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
                           (rel,'isolation',file.stat().st_size,key))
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
