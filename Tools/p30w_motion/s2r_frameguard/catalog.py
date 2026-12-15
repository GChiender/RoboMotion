"""Frozen simulation run index and links to previous time assumptions."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/画面复核01')
SCOPES=('motion','real','pipe')
KEYS={'巡检/执行':'runs','巡检/到站':'stops','巡检/横穿':'zone','巡检/开场':'start','巡检/长重复':'dwell','巡检/长重复正常':'control',
    'motion/正式/整场对照':'inertia','motion/正式/D逐轴差':'axes','motion/正式/边沿':'edges',
    'real/正式/解码对照':'decode','real/正式/原场告警':'alarms','real/正式/注入对照':'attack',
    'real/正式/D追加转动对照':'turn','pipe/正式/时限反例':'bound','pipe/正式/流水线':'pipe',
    'pipe/正式/板端':'board'}
def tag_for(name):
    return 'frameguard_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX frameguard_case ON frameguard_runs(site,profile);
    CREATE UNIQUE INDEX frameguard_photo ON frameguard_stops(site,profile,station);
    CREATE UNIQUE INDEX frameguard_zone_id ON frameguard_zone(site,profile);
    CREATE VIEW frameguard_patrol AS
        SELECT r.*,h.prior_both,h.label,h.family,h.full_path AS prior_path,
               f.path AS full_path,m.path AS exposures,z.entry_raw_ms,z.inside50_ms,z.body_before_ms,z.gap_mm
        FROM frameguard_runs r JOIN pairpath_patrol h ON h.site=r.site AND h.trace=r.parent_trace AND r.mode=h.mode
            AND r.shape_sha256=h.shape_sha256 AND r.route_sha=h.route_sha AND h.profile='rx20'
        JOIN files f ON f.path='{base}'||r.profile||'/4/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        JOIN files m ON m.path='{base}'||r.profile||'/4/ok/'||r.site||'/单穿/camera.npz' AND m.sha256=r.clock_sha
        JOIN frameguard_zone z ON r.site=z.site AND r.profile=z.profile;
    CREATE VIEW frameguard_visits AS
        SELECT v.*,p.family,p.full_path,f.path AS snapshot
        FROM frameguard_stops v JOIN frameguard_patrol p USING(site,profile)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW frameguard_review AS SELECT * FROM frameguard_patrol
        WHERE qualified!=1 OR prior_both!=1 OR profile!='clean';
    CREATE VIEW frameguard_extended AS SELECT a.*,f.path AS full_path FROM frameguard_dwell a JOIN files f ON f.path='{ROOT}/'||a.source AND f.sha256=a.trace;
    CREATE VIEW frameguard_first AS
        SELECT a.*,f.path AS full_path FROM frameguard_start a JOIN files f
        ON f.path='{ROOT}/'||a.source AND f.sha256=a.trace;
    """)
    for sql,expected in [('count(*),count(distinct site),count(distinct full_path) FROM frameguard_patrol',(140,32,140)),
        ('count(*) FROM frameguard_visits',(db.execute('select sum(visits) from frameguard_runs').fetchone()[0],)),
        ('count(*) FROM frameguard_first',(24,)),("count(*),sum(axis like '%_joint'),sum(axis in ('gyro_x','gyro_y','gyro_z')) FROM frameguard_axes",(19,16,3)), ('count(*) FROM frameguard_extended',(40,)),
        ('count(*) FROM frameguard_patrol where profile="clean" and qualified=1',(32,))]:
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
                           (rel,'frameguard',file.stat().st_size,key))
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
                layers=len(used),missions=204,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
