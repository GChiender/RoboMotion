"""Content-addressed patrol and calibration joins over the previous local catalogue."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
from s2r_frontier.bundle import safe_copy, table, require, check, sha
from .recover import DATABASE as SQLITE

ROOT=Path('视觉/驱动分离01')
SCOPES=('echo','hold','sight','lens')
KEYS={'标定/搜索':'fit','分离/窗口':'windows','分离/单轮':'events','分离/时段':'periods','整段/关节':'axes',
    '整段/自由仿真':'free','整段/双摄':'cameras','对照/关联':'pairs','对照/转移':'macro','巡检/工单':'orders',
    '巡检/到站':'stations','echo/正式/逐项':'echo','sight/正式/同帧':'sight','hold/正式/分摊':'load',
    'hold/正式/汇总':'contacts','lens/正式/帧索引':'frames'}

def tag_for(name):
    return 'ip_'+KEYS.get(name,'data_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/ok/'
    db.executescript(f"""
    CREATE UNIQUE INDEX ip_event_key ON ip_events(clip,axis,event_ns,lag);
    CREATE UNIQUE INDEX ip_echo_key ON ip_echo(clip,axis,event_ns);
    CREATE UNIQUE INDEX ip_pair_key ON ip_pairs(clip,axis,event_ns,lag);
    CREATE UNIQUE INDEX ip_order_key ON ip_orders(site);
    CREATE UNIQUE INDEX ip_frame_key ON ip_frames(clip,camera,seq);
    CREATE VIEW ip_register AS SELECT e.*,r.session,r.phase_ns,r.status,r.first_ns,r.prior_ns,
           r.host_gap,r.direction,r.two_levels,p.relative_ms,p.early_measured
        FROM ip_events e JOIN ip_echo r USING(clip,axis,event_ns)
        JOIN ip_pairs p USING(clip,axis,event_ns,lag);
    CREATE VIEW ip_patrol AS
        SELECT o.*,p.family,p.old_path AS base_path,p.full_path AS pressure_path,
           f.path AS full_path, j.path AS frames, 1 AS offline, 'REVIEW' AS deployment
        FROM ip_orders o JOIN dc_patrol p ON p.site=o.site AND p.both_pass=o.previous AND p.geometry_sha=o.shape
        JOIN dc_orders a ON a.site=p.site AND a.baseline=o.base_trace AND a.pressure=o.pressure_trace
        JOIN files f ON f.path='{base}'||o.site||'/'||o.source AND f.sha256=o.trace
        JOIN files j ON j.path LIKE '{base}'||o.site||'/%-rgb.npz' AND j.sha256=o.rgb;
    CREATE VIEW ip_visits AS
        SELECT d.*,p.family,p.full_path,p.frames,f.path AS snapshot
        FROM ip_stations d JOIN ip_patrol p USING(site)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||d.station||'.png') AND f.sha256=d.photo;
    CREATE VIEW ip_optic AS
        SELECT q.*,a.sha256 AS start_sha,b.sha256 AS end_sha
        FROM ip_sight q JOIN ip_frames a ON a.clip=q.clip AND a.camera=q.camera AND a.seq=q.start_seq
        JOIN ip_frames b ON b.clip=q.clip AND b.camera=q.camera AND b.seq=q.end_seq;
    """)
    for query,expected in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM station_worlds',(500,)*4),
       ('count(*),count(distinct site),count(distinct shape) FROM ip_patrol',(32,)*3),
       ('count(*) FROM ip_visits',(96,)),('count(*) FROM ip_register',(12726,)),('count(*) FROM ip_optic',(963,)),
       ('count(*) FROM ip_windows',(19089,)),('count(*) FROM ip_axes',(576,))]:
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
                           (rel,'impulse',file.stat().st_size,key))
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
