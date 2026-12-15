"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/相邻交接01')
SCOPES=('settle','link','rear')
KEYS={'评估point/执行':'single','评估area/执行':'multi','调度/摘要':'jobs','调度/排班':'budget',
      '处理/交接':'timing','实测/整场':'gpu','处理/长测':'runs','处理/局部':'local','处理/窗口':'probe',
      '处理/相位':'phase','处理/相邻':'handoff','实测/资源':'loads','补测/补测':'debt','补测/明细':'cascade',
      '先到/逐对':'heads','到达/逐对':'alternate','先导评估/执行':'pilot','link/正式/D双摄':'capture','link/正式/拆分15Hz':'split',
      'link/正式/2775载荷对照':'udp','settle/正式/回放':'initial','settle/正式/关节':'axes','settle/正式/合计':'turn',
      'rear/正式/注入':'freeze','rear/正式/交付':'observed','rear/正式/判据':'sampling'}
def tag_for(name):return 'handover_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX handover_stamp ON handover_timing(source,seq);
    CREATE UNIQUE INDEX handover_image ON handover_gpu("index");
    CREATE UNIQUE INDEX handover_site ON handover_multi(site);
    CREATE VIEW handover_map AS SELECT m.site,g.label,g.family,m.mode,g.reason AS prior_reason,g.fault_ms AS prior_ms,
       p.reason AS point_reason,p.fault_ms AS point_ms,p.visits AS point_visits,p.qualified AS point_ok,
       m.reason,m.qualified,m.visits,m.pending_capture,m.home_mm,m.home_deg,m.end_ms,m.fault_ms,
       m.travel_mm,m.quiet_ms,m.zero_ms,m.cross_covered,m.axes,m.checked,m.revoked,m.restarts,
       m.repeat_windows,m.first_alarm_ms,x.path AS source
       FROM handover_multi m JOIN handover_single p USING(site) JOIN iso_map g ON g.site=m.site
       JOIN files x ON x.path='{prefix}/实跑area/试验/pauseC/4/ok/'||m.site||'/'||m.source AND x.sha256=m.trace
       WHERE p.shape_sha256=m.shape_sha256 AND p.route_sha=m.route_sha;
    CREATE VIEW handover_clock AS SELECT t.seq,t.measure_seq,t.transfer_seq,t.rx_ns,t.service_ns,t.wait_ns,t.latency_ns,
       t.late,t.offset,t.handoff_ns,t.gate,t.slack_ns,t.phases_late,t.changes,p.latency_ns AS old_ns,p.late AS old_late,
       a.sides,a.delta,a.new_late AS late_if_adjusted,b.lead_ns,b.idle_ns,b.need_ns,b.need20_ns,b.phase_count,l.rf,l.rr,c.rx_diff
       FROM handover_timing t JOIN handover_timing p ON p.seq=t.seq AND p.rx_ns=t.rx_ns AND p.measure_seq=t.measure_seq
       JOIN handover_gpu g ON g."index"=t.seq-7 AND g.seq=t.measure_seq AND g.due_latency_ns=t.latency_ns
       JOIN handover_split l ON l.seq=t.seq AND l.d_seq=t.transfer_seq AND l.old=t.rx_ns
       JOIN handover_heads b ON b.seq=t.seq AND b.source=t.transfer_seq JOIN handover_capture c ON c.seq=l.d_seq JOIN handover_alternate a ON a.seq=l.seq
       WHERE t.source='new' AND p.source='old';
    CREATE VIEW handover_motion AS SELECT s.*,p.abs_deg AS base_deg,p.leg AS base_leg,p.wheel AS base_wheel
       FROM handover_initial s JOIN iso_motion p ON s.key=p.key AND s.hold=p.hold
       WHERE p.lead=120 AND p.model=0;
    """)
    for name,count in [('map',32),('clock',8074),('probe',1536),('phase',40),('budget',300),('jobs',40),
        ('gpu',8082),('local',4),('single',32),('multi',32),('motion',104),('axes',1664),('capture',5301),
        ('heads',8074),('pilot',1),('udp',67),('cascade',2352)]:
        require(db.execute('SELECT count(*) FROM handover_'+name).fetchone()==(count,),name)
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
                           (rel,'split',file.stat().st_size,key))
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
                layers=len(used),missions=65,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
