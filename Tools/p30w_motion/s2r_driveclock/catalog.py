"""Content-addressed patrol and calibration joins over the previous local catalogue."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
from s2r_frontier.bundle import safe_copy, table, require, check, sha
from .recover import DATABASE as SQLITE

ROOT=Path('视觉/轮驱时序01')
SCOPES=('spec','admit','patrol')
KEYS={'调度/逐图调度':'orders','验证/动作':'clips','验证/阶跃':'steps','验证/轴表':'axes','验证/自由轨迹':'components','验证/阈值':'thresholds',
      '迁移/标定':'fit','迁移/逐次':'samples','迁移/对照':'pairs','迁移/预测':'predictions','整段/整段':'runs',
      'spec/正式/实录':'spec','admit/正式/历史A':'admit','patrol/正式/逐图':'rooms',
      'patrol/正式/逐站':'stations','patrol/正式/来源':'sources','patrol/正式/未知帧对照':'unknown'}

def tag_for(name):
    return 'dc_'+KEYS.get(name,'data_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/ok/'
    db.executescript(f"""
    CREATE UNIQUE INDEX dc_events ON dc_steps(clip,event_ns,axis);
    CREATE UNIQUE INDEX dc_channels ON dc_axes(clip,axis);
    CREATE UNIQUE INDEX dc_scenarios ON dc_rooms(site);
    CREATE UNIQUE INDEX dc_slots ON dc_stations(site,station);
    CREATE UNIQUE INDEX dc_lag ON dc_runs(clip,lag);
    CREATE UNIQUE INDEX dc_test ON dc_samples(clip,event_ns,axis,lag);
    CREATE VIEW dc_patrol AS
        SELECT r.*,u.state,u.rejected,p.family,p.full_path AS old_path, f.path AS full_path,j.path AS frames,
           p.qualified AS baseline_pass, CASE WHEN r.qualified_0=1 AND r.qualified_5_5=1 THEN 1 ELSE 0 END AS both_pass,
           1 AS offline,'REVIEW' AS deployment
        FROM dc_rooms r JOIN ws_patrol p ON p.arm='ok' AND p.site=r.site AND p.qualified=r.qualified_0
        JOIN dc_sources s ON s.site=r.site AND s.arm='pressure'
        JOIN dc_orders u ON u.site=s.site AND u.pressure=s.trace AND u.camera=s.rgb AND u.baseline=p.trace
        JOIN files f ON f.path='{base}'||s.site||'/'||s.source AND f.sha256=s.trace
        JOIN files j ON j.path LIKE '{base}'||s.site||'/%-rgb.npz' AND j.sha256=s.rgb;
    CREATE VIEW dc_evidence AS
        SELECT e.*,a.real_phase,a.sim_phase,a.free_rmse,c.command_sha,c.state_sha,c.mit_sha
        FROM dc_steps e JOIN dc_axes a USING(clip,axis) JOIN dc_clips c USING(clip)
        WHERE e.event_ns BETWEEN c.on_ns AND c.off_ns AND e.seed_ns<e.event_ns;
    CREATE VIEW dc_transfer AS
        SELECT s.*,b.wheel_rmse,b.leg_rmse,b.gyro_rmse,b.yaw_rmse_deg,b.tilt_rmse_deg
        FROM dc_pairs s JOIN dc_runs b USING(clip,lag);
    CREATE VIEW dc_visits AS
        SELECT d.*,p.family,p.both_pass,p.full_path,p.frames,f.path AS photo
        FROM dc_stations d JOIN dc_patrol p USING(site)
        LEFT JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||d.station||'.png');
    """)
    for query,expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM station_worlds',(500,)*4),
        ('count(*),count(distinct site),count(distinct geometry_sha) FROM dc_patrol',(32,)*3),
        ('count(*) FROM dc_visits',(96,)),('count(*) FROM dc_evidence',(2437,)),
        ('count(*) FROM dc_transfer',(20,)),('count(*) FROM dc_components',(152,)),
        ('count(*) FROM dc_samples',(17982,)),('count(*) FROM dc_admit',(4,))]:
        actual=db.execute('SELECT '+query).fetchone()
        require(actual==expected,str((query,actual,expected)))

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
                           (rel,'driveclock',file.stat().st_size,key))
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
                layers=len(used),missions=32,new_layouts=0,layouts=500)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
