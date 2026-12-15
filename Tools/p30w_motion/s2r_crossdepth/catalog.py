"""Index only the frozen layouts, results, motion evidence and content paths."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/横穿深度01')
SCOPES=('phase','common','twins')
KEYS={'巡检/工单':'orders','巡检/执行':'runs','巡检/到站':'stops','巡检/横穿':'zone','巡检/相机':'cameras',
      '巡检/配对':'pairs','巡检/时窗':'exposures','巡检/配对时钟':'timing','巡检/标定':'fit','巡检/时差':'shift',
      'phase/正式/汇总':'motion','phase/正式/逐轴':'axes','phase/正式/初动':'delays','phase/正式/轮心汇总':'hubs',
      'twins/正式/近邻序列':'driver','twins/正式/人为重复':'freeze','common/正式/闭环':'faults','common/正式/来源':'refs'}
def tag_for(name):return 'depth_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX depth_key ON depth_orders(site);
    CREATE UNIQUE INDEX depth_case ON depth_runs(site,arm);
    CREATE UNIQUE INDEX depth_photo ON depth_stops(site,arm,station);
    CREATE UNIQUE INDEX depth_zone_id ON depth_zone(site,arm,distance);
    CREATE UNIQUE INDEX depth_event_id ON depth_exposures(site,arm,window,seq);
    CREATE VIEW depth_patrol AS
        SELECT r.*,o.approved,o.combined,o.old_approved,o.old_depth,z.entry_raw_ms,z.inside50_ms,z.peak_depth_mm,
               z.body_before_ms,z.cmd_before_ms,z.cross_mid,z.qualified_depth,z.diagnosis,f.path AS full_path,
               w.label,w.family
        FROM depth_runs r JOIN depth_orders o USING(site,mode,shape_sha256,design,tasks,route_sha)
        JOIN aisle_worlds w USING(site,shape_sha256) JOIN depth_zone z USING(site,arm,trace)
        JOIN files f ON f.path='{base}'||r.arm||'/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        WHERE z.distance=1.2 AND r.trace=CASE r.arm WHEN 0 THEN o.base WHEN 4 THEN o.candidate WHEN 5.5 THEN o.stress END;
    CREATE VIEW depth_visits AS
        SELECT v.*,p.family,p.full_path,f.path AS snapshot
        FROM depth_stops v JOIN depth_patrol p USING(site,arm,mode)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW depth_history AS
        SELECT p.*,z.entry_raw_ms AS earlier_entry,z.peak_depth_mm AS earlier_depth,
               z.inside50_ms AS earlier_dwell,z.body_before_ms AS earlier_lead,h.full_path AS earlier_path
        FROM depth_patrol p JOIN aisle_patrol h USING(site,arm,shape_sha256,mode,tasks,route_sha)
        JOIN depth_zone z ON z.site=p.site AND z.arm=p.arm AND z.trace=h.trace AND z.distance=1.4;
    CREATE VIEW depth_real_clocks AS SELECT d.*,r.front_window,r.rear_window,r.front_vote,r.rear_vote
        FROM depth_timing d JOIN depth_driver r USING(seq,front_v4l2_ns);
    CREATE VIEW depth_failures AS SELECT x.*,y.trace,y.clock,y.rgb FROM depth_faults x JOIN depth_refs y USING(job,extended);
    """)
    for sql,expected in [
        ('count(*),count(distinct site),count(distinct trace),count(distinct full_path) FROM depth_history',(96,32,96,96)),
        ('count(*) FROM depth_visits',db.execute('SELECT count(*) FROM depth_stops').fetchone()),
        ('count(*) FROM depth_real_clocks',(401,)),('count(*) FROM depth_cameras',(480,)),
        ('count(*) FROM depth_failures',(20,)),('count(*) FROM depth_zone',(192,)),('count(*) FROM depth_pairs',(64,))]:
        actual=db.execute('SELECT '+sql).fetchone()
        require(actual==expected,str((sql,actual,expected)))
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
                           (rel,'depth',file.stat().st_size,key))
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
