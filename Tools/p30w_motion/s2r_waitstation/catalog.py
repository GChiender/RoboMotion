"""Content-addressed patrol and calibration joins over the previous local catalogue."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
from s2r_frontier.bundle import safe_copy, table, require, check, sha
from .recover import DATABASE as SQLITE

ROOT = Path('视觉/到站等候01')
SCOPES=('edge','load','sign')
KEYS={'评估/巡检':'runs','评估/逐站':'gate','评估/成绩':'counts','评估/对照':'prior',
    'edge/正式/挡片否决':'masks','edge/正式/追加否决':'lighting','edge/正式/历史实录':'cameras',
    'load/正式/逐轮':'loads','load/正式/首动':'load_onsets','sign/正式/首动':'axes','sign/正式/分组':'groups'}

def tag_for(name):
    return 'ws_'+KEYS.get(name,'data_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX ws_site ON ws_runs(arm,site);
    CREATE UNIQUE INDEX ws_clock ON ws_gate(arm,site,station);
    CREATE UNIQUE INDEX ws_legacy ON ws_prior(site,station);
    CREATE UNIQUE INDEX ws_edge ON ws_axes(clip,arm,axis);
    CREATE VIEW ws_patrol AS
        SELECT r.*,p.label,p.family,p.full_path AS old_path,p.qualified AS old_pass,
               f.path AS full_path,j.path AS full_frames,l.path AS full_review,a.path AS full_control,
               d.path AS full_contact,w.path AS full_shaft,1 AS offline,'REVIEW' AS deployment
        FROM ws_runs r JOIN wh_patrol p ON p.arm='C05_v100' AND p.site=r.site AND p.trace=r.old_trace
        CROSS JOIN files f ON f.path='{base}'||r.path AND f.sha256=r.trace
        CROSS JOIN files j ON j.path='{base}'||r.frames_path AND j.sha256=r.rgb
        CROSS JOIN files l ON l.path='{base}'||r.review_path AND l.sha256=r.log
        CROSS JOIN files a ON a.path='{base}'||r.control_path AND a.sha256=r.stand
        CROSS JOIN files d ON d.path='{base}'||r.contact_path AND d.sha256=r.contact
        CROSS JOIN files w ON w.path='{base}'||r.shaft_path AND w.sha256=r.shaft
        WHERE r.device=0 AND p.qualified=r.old_qualified;
    CREATE VIEW ws_stations AS
       SELECT g.*,b.delay_ms AS previous_ms,b.approved AS previous_approval,p.qualified,
         p.full_path,p.full_contact,p.full_shaft,f.path AS snapshot
       FROM ws_gate g JOIN ws_patrol p USING(arm,site)
       LEFT JOIN ws_prior b USING(site,station)
       CROSS JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||g.station||'.png')
          AND f.sha256=g.photo;
    CREATE VIEW ws_calibration AS
       SELECT a.*,m.mit_sha,m.state_sha,m.sensor_sha,m.se2_sha,m.board_gaps,m.host_gaps,
        e.error_ms,e.lo_ms,e.hi_ms FROM ws_axes a JOIN wh_motion m USING(clip,arm)
        JOIN wh_edges e ON e.arm=a.arm AND e.clip=a.clip AND e.channel=a.axis AND e.screen4=a.screen4
        WHERE a.on_ns=m."on";
    """)
    for query,expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM station_worlds',(500,)*4),
        ('count(*),count(distinct full_path),count(distinct site) FROM ws_patrol',(51,51,32)),
        ('count(*),sum(qualified),sum(complete) FROM ws_patrol WHERE arm="ok"',(32,31,32)),
        ('count(*),sum(approved),sum(motion_ticks) FROM ws_stations',(141,129,0)),
        ('count(*) FROM ws_prior',(94,)),('count(*) FROM ws_loads',(536,)),
        ('count(*),sum(strict),sum(shared) FROM ws_calibration',(192,8,141)),
        ('count(*),sum(old_miss),sum(new_miss) FROM ws_masks',(420,120,60))]:
        got=db.execute('SELECT '+query).fetchone()
        require(got==expected,query+' returned '+str(got))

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
                           (rel,'waitstation',file.stat().st_size,key))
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
                layers=len(used),missions=51,new_layouts=0,layouts=500)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
