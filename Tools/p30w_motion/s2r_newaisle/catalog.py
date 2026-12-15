"""Index only the frozen layouts, results, motion evidence and content paths."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/新通道01')
SCOPES=('grip','texture','closed','atlas')
KEYS={'巡检/布局':'layouts','巡检/工单':'orders','巡检/执行':'runs','巡检/到站':'stops','巡检/分组':'groups',
    'grip/正式/汇总':'fits','grip/正式/逐轴':'axes','grip/正式/衰减逐轴':'faded',
    'grip/正式/自由':'motions','grip/正式/衰减自由':'trial','texture/正式/逐图':'masks',
    'closed/正式/闭环':'closed','closed/正式/来源':'closed_refs','closed/正式/遥测':'sensors',
    'closed/正式/图像':'pixels','巡检/配对':'pairs','巡检/入区':'boundary'}
def tag_for(name):return 'aisle_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX aisle_key ON aisle_orders(site);
    CREATE UNIQUE INDEX aisle_case ON aisle_runs(site,arm);
    CREATE UNIQUE INDEX aisle_photo ON aisle_stops(site,arm,station);
    CREATE VIEW aisle_worlds AS
        SELECT site,label,family,grid_cm,shape_sha256 FROM station_worlds
        UNION ALL SELECT site,label,family,grid_cm,shape_sha256 FROM aisle_layouts;
    CREATE VIEW aisle_patrol AS
        SELECT r.*,o.approved,o.rejected,l.family,l.east,l.label,l.kind,l.ordering,
            f.path AS full_path,v.path AS frames
        FROM aisle_runs r JOIN aisle_orders o USING(site,mode,shape_sha256,design,tasks,route_sha)
        JOIN (SELECT site,shape_sha256,mode,family,east,label,kind,"order" AS ordering FROM aisle_layouts) l USING(site,shape_sha256,mode)
        JOIN files f ON f.path='{base}'||r.arm||'/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        JOIN files v ON v.path LIKE '{base}'||r.arm||'/ok/'||r.site||'/%/'||r.site||'-rgb.npz' AND v.sha256=r.rgb
        WHERE r.trace=CASE r.arm WHEN 0 THEN o.base WHEN 4 THEN o.candidate WHEN 5.5 THEN o.stress END;
    CREATE VIEW aisle_visits AS
        SELECT v.*,p.family,p.full_path,p.frames,f.path AS snapshot
        FROM aisle_stops v JOIN aisle_patrol p USING(site,arm,mode)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW aisle_wheels AS SELECT *, 'fixed' AS mode FROM aisle_axes UNION ALL SELECT * FROM aisle_faded;
    CREATE VIEW aisle_counterfactual AS SELECT c.*,r.trace,r.rgb FROM aisle_closed c JOIN aisle_closed_refs r USING(site,source,width);
    """)
    for sql,expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM aisle_worlds',(532,)*4),
        ('count(*),count(distinct site),count(distinct trace),count(distinct full_path) FROM aisle_patrol',(96,32,96,96)),
        ('count(*) FROM aisle_visits',db.execute('SELECT count(*) FROM aisle_stops').fetchone()),
        ('count(*) FROM aisle_counterfactual',(6,)),('count(*) FROM aisle_wheels',(768,)),
        ('count(*) FROM aisle_masks',(448,)),('count(*) FROM aisle_pairs',(64,)),('count(*) FROM aisle_boundary',(99,))]:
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
                           (rel,'aisle',file.stat().st_size,key))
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
                layers=len(used),missions=96,new_layouts=32,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
