"""Index only the frozen layouts, results, motion evidence and content paths."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/双摄实钟01')
SCOPES=('fault','encoder','boot')
KEYS={'巡检/工单':'orders','巡检/执行':'runs','巡检/到站':'stops','巡检/横穿':'zone','巡检/相位':'bounds',
    'fault/正式/闭环':'fault','fault/正式/移相':'shifts','fault/正式/配对':'pairs','fault/正式/来源':'sources',
    'encoder/正式/闭合':'closure','encoder/正式/逐轴':'axes','encoder/正式/姿态节拍':'imu',
    'encoder/正式/降频':'rates','encoder/正式/复演':'repeat','encoder/正式/峰值':'peaks',
    'encoder/正式/相位':'phase','encoder/正式/差分':'differences','encoder/正式/时钟':'sensors',
    'boot/正式/开流检查':'streams','boot/正式/动作窗':'actions','boot/正式/后段漂移':'drift',
    'boot/正式/有效配对':'pairing','boot/正式/因果复算':'causal','boot/正式/未配对':'unpaired',
    'boot/正式/缺号':'gaps','boot/正式/误差':'errors'}
def tag_for(name):return 'camloop_'+KEYS[name]

def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX camloop_key ON camloop_orders(site);
    CREATE UNIQUE INDEX camloop_case ON camloop_runs(site,profile);
    CREATE UNIQUE INDEX camloop_photo ON camloop_stops(site,profile,station);
    CREATE UNIQUE INDEX camloop_zone_id ON camloop_zone(site,profile);
    CREATE VIEW camloop_patrol AS
        SELECT r.*,o.prior_both,o.fast_result,o.status,h.label,h.family,h.full_path AS prior_path,
               f.path AS full_path,m.path AS exposures,z.entry_raw_ms,z.inside50_ms,z.body_before_ms,z.gap_mm
        FROM camloop_runs r JOIN camloop_orders o USING(site,mode,shape_sha256,route_sha)
        JOIN depth_patrol h ON h.site=r.site AND h.trace=r.parent_trace AND r.mode=h.mode
            AND r.shape_sha256=h.shape_sha256 AND r.route_sha=h.route_sha AND h.arm=4
        JOIN files f ON f.path='{base}'||r.profile||'/4/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        JOIN files m ON m.path='{base}'||r.profile||'/4/ok/'||r.site||'/单穿/camera.npz' AND m.sha256=r.clock_sha
        LEFT JOIN camloop_zone z ON r.site=z.site AND r.profile=z.profile;
    CREATE VIEW camloop_visits AS
        SELECT v.*,p.family,p.full_path,f.path AS snapshot
        FROM camloop_stops v JOIN camloop_patrol p USING(site,profile)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW camloop_review AS SELECT * FROM camloop_patrol WHERE reason!='complete' OR prior_both!=1;
    """)
    for sql,expected in [('count(*),count(distinct site),count(distinct full_path),sum(pixels) FROM camloop_patrol',(96,32,96,289836)),
        ('count(*) FROM camloop_visits',(96,)),('count(*) FROM camloop_review',(68,)),
        ('count(*) FROM camloop_fault',(42,)),('count(*) FROM camloop_bounds',(200,))]:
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
                           (rel,'camloop',file.stat().st_size,key))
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
