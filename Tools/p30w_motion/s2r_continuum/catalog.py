"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/连续时钟01')
SCOPES=('brake','yawcam','runclock')
KEYS={'跨版':'routes','循环/同图':'cycle','循环/小计':'repeated','延长/逐对':'extra','延长/汇总':'period','长测/整场':'continuous_gpu','长测/输入':'continuous_input',
 '长队核对/轨迹':'third','长队核对/全轴':'relay_axes','长队核对/排队时钟':'third_tape','长队核对/派发':'relay_events',
 '评估fresh/执行':'fresh','评估edge/执行':'edge','评估over/执行':'over',
 '调度/摘要':'jobs','调度/排班':'budget','边界':'boundary',
 '处理/逐对':'timing','实测/整场':'gpu','处理/整场':'runs','处理/短窗':'local','处理/短窗计时':'windows',
 '处理/相位':'phase','处理/对照':'paired','实测/资源':'loads','处理/敏感':'sensitive',
 'brake/正式/回放':'brake','brake/正式/逐帧':'angles','brake/正式/逐轴':'axes','brake/正式/校时':'sync',
 'brake/正式/分解':'terms','brake/正式/指令反馈':'torques','yawcam/正式/主窗':'vision',
 'yawcam/正式/同窗':'camera','yawcam/正式/图像':'jpeg','yawcam/正式/同点':'points',
 'runclock/正式/轨迹':'first','runclock/正式/排队时钟':'first_tape','runclock/正式/逐轴':'first_axes',
 '联合核对/轨迹':'second','联合核对/排队时钟':'second_tape','联合核对/逐轴':'second_axes'}
def tag_for(name):return 'series_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX series_stamp ON series_timing(seq);
    CREATE UNIQUE INDEX series_image ON series_gpu("index");
    CREATE UNIQUE INDEX series_site ON series_fresh(site);
    CREATE VIEW series_map AS SELECT a.site,p.label,p.family,a.mode,a.reason,a.qualified,a.visits,a.pending_capture,
      a.home_mm,a.home_deg,a.end_ms,a.fault_ms,a.axes,a.checked,a.cross_covered,a.restarts,
      e.qualified AS edge_ok,e.visits AS edge_visits,e.home_mm AS edge_home,e.end_ms AS edge_end,
      b.approved,b.pending,b.not_taken,b.first_mit,b.first_plant,b.commanded,b.revoked,b.stopped,b.travel,b.yaw,
      x.path AS source,p.visits AS prior_visits
      FROM series_fresh a JOIN series_over o USING(site) JOIN series_edge e USING(site)
      JOIN series_boundary b USING(site) JOIN ahead_map p USING(site)
      JOIN files x ON x.path='{prefix}/实跑fresh/试验/pauseC/4/ok/'||a.site||'/'||a.source AND x.sha256=a.trace
      WHERE e.shape_sha256=a.shape_sha256 AND a.shape_sha256=o.shape_sha256 AND
      e.route_sha=a.route_sha AND a.route_sha=o.route_sha AND o.visits=b.approved AND o.pending_capture=b.pending;
    CREATE VIEW series_worlds AS SELECT w.*,g.width,g.height,g.obstacles,g.checkpoints,g.cohort,
       CASE WHEN t.site IS NULL THEN 'historical' WHEN t.site IN ('V701','V707','V719','V721') THEN 'control' ELSE 'queue' END AS use_scope,
       t.qualified,t.visits,t.home_mm,t.home_deg,t.revoked,t.source
       FROM aisle_worlds w JOIN gap_layouts g ON w.site=g.site AND g.shape=w.shape_sha256 AND g.grid_cm=w.grid_cm
       LEFT JOIN series_map t ON t.site=w.site AND w.family=t.family AND w.label=t.label;
    CREATE VIEW series_clock AS SELECT t.*,p.owner AS original_site,p.phase AS original_use,c.owner AS fresh_site,
      c.phase AS fresh_use,c.tick_ms,c.after_fault AS after_stop
      FROM series_timing t JOIN ahead_clock a ON a.seq=t.seq AND a.measure_seq=t.measure_seq
        AND a.rx_ns=t.rx_ns AND a.latency_ns=t.old_ns AND a.late=t.old_late
      JOIN series_gpu g ON g."index"=t.seq-7 AND g.seq=t.measure_seq AND g.due_latency_ns=t.latency_ns
      JOIN series_first_tape p ON t.seq=p.seq AND t.front_ns=p.front_ns AND p.commit_ns=t.deadline_ns-t.old_slack
      JOIN series_second_tape c ON t.seq=c.seq AND t.front_ns=c.front_ns AND c.commit_ns=t.commit_ns;
    CREATE UNIQUE INDEX series_long ON series_extra(seq);
    CREATE VIEW series_relay AS SELECT t.*,c.tick_ms,c.owner,c.phase,c.after_fault,a.latency_ns AS earlier_ns,
       i.jpeg,i.rear AS rear_due_ns,i.front AS front_due_ns
       FROM series_extra t JOIN series_third_tape c ON c.seq=t.seq AND t.front_ns=c.front_ns
         AND t.rear_ns=c.rear_ns AND t.commit_ns=c.commit_ns AND t.margin_ns=c.margin_ns
       JOIN series_continuous_gpu g ON g."index"=t.seq-7 AND g.seq=t.measure_seq AND g.due_latency_ns=t.latency_ns
       JOIN series_continuous_input i ON i.due=g.due_ns AND i.jpeg=g.seq AND i.rear=g.rear_due_ns AND i.front=g.front_due_ns
       LEFT JOIN series_timing a ON a.seq=t.seq AND a.rx_ns=t.rx_ns AND a.measure_seq=t.measure_seq;
    CREATE VIEW series_motion AS SELECT b.key,b.session,b.status,b.measured,b.sim,b.err,b.wheel,b.leg,b.gyro,
      p.err AS align_err,q.err AS reverse_err,s.err AS wheel_err,z.err AS both_err,z.wheel AS both_wheel,
      t.entry,t.net,t.lean,t.inertia,v.camera,v.a,v.b,v.start_ms,v.end_ms,v.real AS view_real,v.sim AS view_sim,
      v.optic,v.status AS vision_status,v.series_sim,v.series_yaw
      FROM series_brake b JOIN series_brake p ON b.key=p.key AND p.arm='align0'
      JOIN series_brake q ON b.key=q.key AND q.arm='reverse0'
      JOIN series_sync s ON s.key=b.key AND s.mode='all' AND s.correct=0 AND s.mask=15
      JOIN series_sync z ON z.key=b.key AND z.mode='all' AND z.correct=1 AND z.mask=15
      JOIN series_terms t ON t.key=b.key AND t.method='interp'
      JOIN series_vision v ON v.key=b.key WHERE b.arm='base';
    """)
    for scope,expected in [("1",(532,123,532,532)),("use_scope!='historical'",(32,8,32,32)),("use_scope='queue'",(28,8,28,28))]:
        require(db.execute('SELECT count(*),count(distinct family),count(distinct grid_cm),count(distinct shape_sha256) FROM series_worlds WHERE '+scope).fetchone()==expected,'geometry')
    for name,count in [("routes",32),("cycle",8155),("repeated",2),("relay",13456),('continuous_gpu',13464),('period',3),('map',32),('clock',8074),('motion',26),('timing',8074),('gpu',8082),('budget',300),
        ('jobs',40),('brake',91),('angles',1053),('axes',1456),('sync',832),('camera',260),('jpeg',130),
        ('points',130),('windows',2304),('local',6),('phase',40),('first_tape',8074),('second_tape',8074)]:
        require(db.execute('SELECT count(*) FROM series_'+name).fetchone()==(count,),name)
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
                           (rel,'continuum',file.stat().st_size,key))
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
                layers=len(used),missions=96,with_queues=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
