"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/同图接续01')
SCOPES=('dynamics','history','pixels')
KEYS={'评估/场景':'trials','评估/工单':'orders','评估/逐轴':'axes','评估/站点':'evidence',
 '旧版/场景':'old','旧版/工单':'old_orders','旧版/逐轴':'old_axes','旧版/站点':'old_proof','自动/预算':'budget',
 'history/正式/同序':'sequence','history/正式/同序汇总':'measure','history/正式/逐帧':'tracks','history/正式/异序双路':'shift',
 'dynamics/正式/回放':'ground','dynamics/正式/垂向':'vertical','dynamics/正式/惯性':'inertial',
 'dynamics/正式/逐轴':'motors','dynamics/正式/垂向逐轴':'vz_axes','dynamics/正式/惯性逐轴':'imu_axes',
 'pixels/正式/逐场':'optical','pixels/正式/逐单交接':'seam','pixels/正式/全轨迹':'pose'}
def tag_for(name):return 'tour_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX tour_episode ON tour_trials(site,arm);
    CREATE UNIQUE INDEX tour_order ON tour_orders(site,arm,job);
    CREATE UNIQUE INDEX tour_witness ON tour_evidence(site,arm,job,station);
    CREATE UNIQUE INDEX tour_axis ON tour_axes(site,arm,job,axis);
    CREATE UNIQUE INDEX tour_rx ON tour_sequence(seq);
    CREATE VIEW tour_proof AS
      SELECT t.*,p.delivered,p.pending,p.pairs,p.tape_exhausted,p.pixels,s.home_inflight,
      s.home_serial,s.release_serial,o.reason AS previous_reason,f.path AS path
      FROM tour_trials t JOIN tour_optical p USING(site,arm) JOIN tour_seam s USING(site,arm)
      JOIN tour_old o USING(site,arm)
      JOIN files f ON f.path='{prefix}/连续/'||t.source AND f.sha256=t.trace
      WHERE t.trace=p.trace_sha AND t.reason=p.reason AND t.end_ms=p.end_ms AND t.boundary=s.boundary_count
      AND o.route=t.route AND o.reason=t.old_reason AND o.first_ms IS t.first_ms AND (t.first_ms IS NULL)=(t.arm='before');
    CREATE VIEW tour_map AS
      SELECT t.*,x.shape_sha256,x.grid_cm,x.width,x.height,x.obstacles,b.eligible,b.forecast_ms,
        b.budget_left,j.endpoint_mm AS first_mm,k.endpoint_mm AS second_mm,k.endpoint_deg AS second_deg
      FROM tour_proof t JOIN series_worlds x USING(site,family,label)
      JOIN tour_budget b ON b.site=t.site AND b.route=t.route
      JOIN tour_orders j ON j.arm=t.arm AND j.site=t.site AND j.job='1'
      JOIN tour_orders k ON k.arm=t.arm AND k.site=t.site AND k.job='2'
      WHERE t.arm='normal';
    CREATE VIEW tour_history AS
      SELECT s.*,r.front_ns,r.rear_ns,r.phase,r.owner FROM tour_sequence s JOIN series_relay r
      ON s.seq=r.seq AND s.rx_ns=r.rx_ns AND s.early_commit_ns=r.commit_ns AND s.early_slack_ns=r.slack_ns;
    CREATE VIEW tour_dynamics AS
    """+' UNION ALL '.join(f"SELECT '{name}' AS method,key,lead,arm,trace,measured,sim,err,leg,wheel,gyro FROM tour_{name}"
        for name in ['ground','vertical','inertial'])+';')
    for name,count in [('map',32),('orders',71),('proof',36),('axes',1136),('history',13456),('dynamics',728)]:
        require(db.execute('SELECT count(*) FROM tour_'+name).fetchone()==(count,),name)
    require(db.execute('SELECT count(distinct family),count(distinct shape_sha256),count(distinct grid_cm) FROM tour_map').fetchone()==(8,32,32),'geometry')
    require(db.execute("SELECT sum(c) FROM ("+" UNION ALL ".join('SELECT count(*) AS c FROM tour_'+k for k in ('motors','vz_axes','imu_axes'))+")").fetchone()==(11648,),'motion')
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
                           (rel,'sameworld',file.stat().st_size,key))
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
                layers=len(used),missions=71,with_queues=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
