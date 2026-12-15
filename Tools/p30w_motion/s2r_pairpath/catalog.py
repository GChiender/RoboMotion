"""Frozen simulation run index and links to previous time assumptions."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/双摄链路01')
SCOPES=('cadence','link','outage','content')
KEYS={'巡检/执行':'runs','巡检/到站':'stops','巡检/横穿':'zone',
    '分析/阶段':'timeline','分析/阶段分布':'distribution','分析/预算':'budgets','分析/余量':'margin',
    '分析/推理':'inference','分析/推理汇总':'metrics','分析/前后差':'delta','分析/跨钟':'clock',
    'GPU/benchmark':'benchmark','outage/正式/闭环':'fault','outage/正式/投递':'delivery',
    'cadence/正式/16轴':'axes','cadence/正式/时延':'latency','cadence/正式/全场':'segments',
    'link/正式/D全段界':'bounds','link/正式/到达下界':'arrivals','content/正式/告警':'repeated'}
def tag_for(name):
    return 'pairpath_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX pairpath_case ON pairpath_runs(site,profile);
    CREATE UNIQUE INDEX pairpath_photo ON pairpath_stops(site,profile,station);
    CREATE UNIQUE INDEX pairpath_zone_id ON pairpath_zone(site,profile);
    CREATE VIEW pairpath_patrol AS
        SELECT r.*,h.prior_both,h.label,h.family,h.full_path AS prior_path,
               f.path AS full_path,m.path AS exposures,z.entry_raw_ms,z.inside50_ms,z.body_before_ms,z.gap_mm
        FROM pairpath_runs r JOIN camloop_patrol h ON h.site=r.site AND h.trace=r.parent_trace AND r.mode=h.mode
            AND r.shape_sha256=h.shape_sha256 AND r.route_sha=h.route_sha AND h.profile='edge10'
        JOIN files f ON f.path='{base}'||r.profile||'/4/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        JOIN files m ON m.path='{base}'||r.profile||'/4/ok/'||r.site||'/单穿/camera.npz' AND m.sha256=r.clock_sha
        JOIN pairpath_zone z ON r.site=z.site AND r.profile=z.profile;
    CREATE VIEW pairpath_visits AS
        SELECT v.*,p.family,p.full_path,f.path AS snapshot
        FROM pairpath_stops v JOIN pairpath_patrol p USING(site,profile)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW pairpath_review AS SELECT * FROM pairpath_patrol WHERE qualified!=1 OR prior_both!=1;
    CREATE VIEW pairpath_capture AS SELECT t.*,l.history_deficit_ns,l.stress_tail_ns,l.board_ns
        FROM pairpath_timeline t JOIN pairpath_bounds l USING(seq);
    """)
    for sql,expected in [('count(*),count(distinct site),count(distinct full_path),sum(complete) FROM pairpath_patrol',(70,32,70,32)),
        ('count(*) FROM pairpath_visits',(db.execute('select sum(visits) from pairpath_runs').fetchone()[0],)),
        ('count(*) FROM pairpath_review',(42,)),('count(*) FROM pairpath_fault',(48,)),
        ('count(*) FROM pairpath_capture',(5294,)),('count(*) FROM pairpath_clock',(160,))]:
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
                           (rel,'pairpath',file.stat().st_size,key))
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
                layers=len(used),missions=70,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
