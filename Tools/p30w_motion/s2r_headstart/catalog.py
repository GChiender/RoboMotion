"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/先到计算01')
SCOPES=('transport','patch','slip','stripe')
KEYS={'评估ahead/执行':'ahead','评估stall/执行':'stall','调度/摘要':'jobs','调度/排班':'budget',
      '预算核对':'span','复测-graded/时间':'second_time','复测-graded/补测':'second_test','补测/时间':'stripe_time','补测/补测':'stripe_test','stripe/正式/全场逐图':'stripe_pixels',
      '处理/交接':'timing','实测/整场':'gpu','处理/长测':'runs','处理/短测':'local','处理/窗口':'probe',
      '处理/相位':'phase','处理/逐对':'paired','实测/资源':'loads','中断':'breaks',
      'transport/正式/D逐对':'capture','transport/正式/高频对照':'split',
      'slip/正式/回放':'initial','slip/正式/关节':'axes','slip/正式/合计':'turn',
      'patch/正式/追加对照':'freeze','patch/正式/实拍':'observed','patch/正式/追加覆盖':'sampling'}
def tag_for(name):return 'ahead_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX ahead_stamp ON ahead_timing(source,seq);
    CREATE UNIQUE INDEX ahead_image ON ahead_gpu("index");
    CREATE UNIQUE INDEX ahead_site ON ahead_ahead(site);
    CREATE VIEW ahead_map AS SELECT m.site,g.label,g.family,m.mode,g.reason AS prior_reason,g.fault_ms AS prior_ms,
       g.visits AS prior_visits,s.reason AS stall_reason,s.fault_ms AS stall_ms,s.revoked,s.quiet_ms,s.zero_ms,
       s.travel_mm,b.same_ms,b.active,b.expired,b.first_mit,m.reason,m.qualified,m.visits,m.pending_capture,
       m.home_mm,m.home_deg,m.end_ms,m.fault_ms,m.cross_covered,m.axes,m.checked,m.restarts,m.first_alarm_ms,x.path AS source
       FROM ahead_ahead m JOIN ahead_stall s USING(site) JOIN ahead_breaks b USING(site) JOIN handover_map g ON g.site=m.site
       JOIN files x ON x.path='{prefix}/实跑ahead/试验/pauseC/4/ok/'||m.site||'/'||m.source AND x.sha256=m.trace
       WHERE s.shape_sha256=m.shape_sha256 AND s.route_sha=m.route_sha;
    CREATE VIEW ahead_clock AS SELECT t.seq,t.measure_seq,t.transfer_seq,t.rx_ns,t.service_ns,t.wait_ns,t.latency_ns,
       t.late,t.handoff,t.adjustment,t.lead,t.prepared,t.device,t.tail,t.slack_ns,t.phases_late,t.changes,
       p.latency_ns AS old_ns,p.late AS old_late,l.bound_front,l.bound_rear,c.first AS first_camera,c.decoded_before
       FROM ahead_timing t JOIN handover_clock p ON p.seq=t.seq AND p.rx_ns=t.rx_ns AND p.measure_seq=t.measure_seq
       JOIN ahead_gpu g ON g."index"=t.seq-7 AND g.seq=t.measure_seq AND g.due_latency_ns=t.latency_ns
       JOIN ahead_split l ON l.seq=t.seq AND l.source=t.transfer_seq AND l.bound_join=t.rx_ns+t.adjustment
       JOIN ahead_capture c ON c.seq=l.source WHERE t.source='new';
    CREATE VIEW ahead_motion AS SELECT s.*,p.abs_deg AS base_deg,p.leg AS base_leg,p.wheel AS base_wheel
       FROM ahead_initial s JOIN handover_motion p ON s.key=p.key AND s.hold=p.hold
       WHERE p.lead=120;
    """)
    for name,count in [('map',32),('span',300),('second_test',8),('second_time',3136),('stripe_pixels',10602),('stripe_test',8),('stripe_time',3136),('clock',8074),('probe',2304),('phase',40),('budget',300),('jobs',40),
        ('gpu',8082),('local',6),('stall',32),('ahead',32),('motion',78),('axes',1248),('capture',5301),
        ('paired',8074),('sampling',33),('breaks',32)]:
        require(db.execute('SELECT count(*) FROM ahead_'+name).fetchone()==(count,),name)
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
                           (rel,'headstart',file.stat().st_size,key))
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
