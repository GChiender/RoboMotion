"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/长程返航01')
SCOPES=('clock','motion','coverage','atlas','media')
KEYS={'三十类/事件':'panel_events','三十类/任务':'panel_runs','三十类/布局':'panel_worlds',
 '三十类/站点':'panel_visits','三十类/路径':'panel_path','atlas/正式/任务':'missions','atlas/正式/逐图':'geometry','atlas/正式/场景':'worlds','atlas/正式/事件':'events',
 'atlas/正式/站点':'arrivals','atlas/正式/路径':'segments','atlas/正式/逐类':'families','atlas/正式/分组':'groups',
 'atlas/正式/复查':'fine','media/正式/场次汇总':'captures','media/正式/双摄配对':'stereo','media/正式/分片复核':'media',
 'media/正式/序列与时钟异常':'drops','原始遥测/数据流':'streams','原始遥测/分片':'packets','原始遥测/边界':'boundaries',
 '补充演练/待传':'planned','评估/场景':'trials','评估/工单':'orders','评估/逐轴':'axes','评估/站点':'evidence',
 '评估/相机':'cameras','评估/交接':'seam','评估/轨迹':'poses',
 '时钟/逐对':'sequence','时钟/汇总':'timings','时钟/截断':'prefix','自动/预算':'budget',
 '原始恢复/清单':'raw_inventory','原始恢复/分类':'categories','coverage/正式/步态时延复核':'edges',
 'coverage/正式/实录覆盖':'coverage','motion/正式/回放':'ground','motion/正式/沉降回放':'gap',
 'motion/正式/逐轴':'motors','motion/正式/沉降逐轴':'gap_motors','clock/正式/逐对':'independent'}
def tag_for(name):return 'lasting_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX lasting_mission ON lasting_missions(site,mode);
    CREATE UNIQUE INDEX lasting_raw_stream ON lasting_packets(id,topic);
    CREATE UNIQUE INDEX lasting_plan ON lasting_planned(id);
    CREATE VIEW lasting_route AS
      SELECT a.*,w.label,w.family,w.shape,w.grid_cm,w.source,g.optimized_m,g.saved_m,g.station_order
      FROM lasting_missions a JOIN lasting_worlds w USING(site) JOIN lasting_geometry g USING(site,label,family,shape)
      JOIN series_worlds s USING(site,label,family,grid_cm) WHERE w.shape=s.shape_sha256;
    CREATE VIEW lasting_panel AS
      SELECT a.* FROM lasting_route a JOIN lasting_panel_runs p USING(site,mode,outcome,events,visits,terminal,distance)
        JOIN lasting_panel_worlds w ON a.site=w.site AND a.grid_cm=w.grid_cm AND a.shape=w.shape;
    CREATE VIEW lasting_uncovered AS
      SELECT i.*,p.destination FROM lasting_raw_inventory i JOIN lasting_planned p ON i.id=p.id
         AND i.sid=p.sid AND i.sha256=p.sha256 AND i.bytes=p.bytes;
    CREATE VIEW lasting_telemetry AS
      SELECT p.*,i.rel,i.bytes,i.sha256 FROM lasting_packets p JOIN lasting_raw_inventory i USING(sid,id)
       WHERE i.category='telemetry';
    CREATE UNIQUE INDEX lasting_episode ON lasting_trials(site,arm);
    CREATE UNIQUE INDEX lasting_order ON lasting_orders(site,arm,job);
    CREATE UNIQUE INDEX lasting_witness ON lasting_evidence(site,arm,job,station);
    CREATE UNIQUE INDEX lasting_axis ON lasting_axes(site,arm,job,axis);
    CREATE UNIQUE INDEX lasting_rx ON lasting_sequence(seq);
    CREATE UNIQUE INDEX lasting_indep ON lasting_independent(seq);
    CREATE UNIQUE INDEX lasting_raw ON lasting_raw_inventory(sid,rel);
    CREATE VIEW lasting_proof AS
      SELECT t.*,p.delivered,p.pending,p.pairs,p.tape_exhausted,p.pixels,s.home_inflight,
        s.home_serial,s.release_serial,f.path AS path
      FROM lasting_trials t JOIN lasting_cameras p USING(site,arm) JOIN lasting_seam s USING(site,arm)
      JOIN lasting_poses g USING(site,arm)
      JOIN files f ON f.path='{prefix}/物理/'||t.arm||'/'||t.source AND f.sha256=t.trace
      WHERE t.trace=p.trace_sha AND g.trace_sha=t.trace AND g.ticks=t.ticks
        AND t.end_ms=p.end_ms AND t.boundary=s.boundary_count;
    CREATE VIEW lasting_map AS
      SELECT t.*,x.shape_sha256,x.grid_cm,x.width,x.height,x.obstacles,b.eligible,
        x.complete AS prior_orders,x.end_ms AS prior_end_ms,
        j.endpoint_mm AS first_mm,k.endpoint_mm AS second_mm,k.endpoint_deg AS second_deg
      FROM lasting_proof t JOIN tour_map x USING(site,family,label,route)
      JOIN lasting_budget b ON b.site=t.site AND b.route=t.route
      JOIN lasting_orders j ON j.arm=t.arm AND j.site=t.site AND j.job='1'
      LEFT JOIN lasting_orders k ON k.arm=t.arm AND k.site=t.site AND k.job='2'
      WHERE t.arm='full' AND t.old_reason=x.reason AND t.old_end_ms=x.end_ms AND x.first_ms=t.old_first_ms;
    CREATE VIEW lasting_clocks AS
      SELECT s.* FROM lasting_sequence s JOIN lasting_independent i
        USING(seq,front_ns,rear_ns,dq_ns,commit_ns,slack_ns,late,latency_ns);
    CREATE VIEW lasting_dynamics AS
      SELECT 'first' AS method,key,lead,arm,trace,measured,sim,err,leg,wheel,gyro FROM lasting_ground
      UNION ALL SELECT 'gap',key,lead,arm,trace,measured,sim,err,leg,wheel,gyro FROM lasting_gap;
    """)
    for name,count in [('panel',150),('route',2660),('events',37175),('segments',13369),('families',123),('arrivals',4146),
        ('telemetry',11039),('streams',39),('media',477),('captures',7),('uncovered',4208),('map',32),('proof',35),('clocks',17940),('prefix',13456),('raw_inventory',4363),('edges',192),('dynamics',728)]:
        require(db.execute('SELECT count(*) FROM lasting_'+name).fetchone()==(count,),name)
    require(db.execute('SELECT count(distinct family),count(distinct shape_sha256),count(distinct grid_cm),sum(prior_orders) FROM lasting_map').fetchone()==(8,32,32,51),'geometry')
    require(db.execute('SELECT (SELECT count(*) FROM lasting_orders)*16=(SELECT count(*) FROM lasting_axes)').fetchone()==(1,),'axes')
    require(db.execute('SELECT sum(bytes),sum(category="partial") FROM lasting_raw_inventory').fetchone()==(44802186260,1),'raw inventory')
    require(db.execute("SELECT count(distinct site),count(distinct family),sum(visits) FROM lasting_route WHERE mode='normal' AND outcome='complete'").fetchone()==(532,123,1596),'patrol')
    require(db.execute("SELECT count(distinct family),sum(outcome='complete') FROM lasting_panel WHERE mode='normal'").fetchone()==(30,30),'panel mismatch')
    require(db.execute('SELECT sum(frames),sum(ok),sum(missing) FROM lasting_media').fetchone()==(283672,283672,67),'media')
    require(db.execute('SELECT count(distinct id),sum(packets) FROM lasting_telemetry').fetchone()==(3394,35975368),'packets')
    require(db.execute('SELECT sum(bytes) FROM lasting_uncovered').fetchone()==(42458953716,),'originals')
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
                           (rel,'endtour',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM lasting_orders").fetchone()[0],with_queues=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
