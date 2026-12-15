"""Extend the patrol index. Expose both incomplete and complete rounds."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/受阻巡检01')
SCOPES=('motion','optic','clear')
KEYS={'评估/工单':'jobs','评估/回执':'receipts','评估/逐轴':'axes','评估/轨迹':'track',
    '评估/分组':'groups','clear/正式/逐单扫掠':'sweep','motion/正式/回放':'physics',
    'motion/正式/反馈':'samples','motion/正式/逐轴':'joints','motion/正式/方法':'variants',
    'optic/正式/像素判读':'lens','optic/正式/停靠复核':'signs','optic/正式/姿态复验':'rig'}
def tag_for(name):return 'barrier_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    db.executescript("""
    CREATE UNIQUE INDEX barrier_task ON barrier_jobs(site,mode,arm);
    CREATE UNIQUE INDEX barrier_state ON barrier_track(site,mode,arm,ms);
    CREATE UNIQUE INDEX barrier_motor ON barrier_axes(site,mode,arm,joint);
    CREATE UNIQUE INDEX barrier_ack ON barrier_receipts(site,mode,arm,idx);
    CREATE VIEW barrier_pairs AS
      SELECT x.site,x.mode,x.label,x.family,x.expected,x.outcome AS baseline,
        y.outcome AS policy,z.outcome AS wait,z.lower_m,z.seconds,z.strict,z.visits,z.folder,
        z.matched-y.matched AS restored,y.matched-x.matched AS learned
      FROM barrier_jobs x JOIN barrier_jobs y USING(site,mode,expected) JOIN barrier_jobs z USING(site,mode,expected)
      WHERE x.arm='baseline' AND y.arm='policy' AND z.arm='wait';
    CREATE VIEW barrier_reference AS
      SELECT a.*,p.outcome AS geometric,c.lower_m AS planned_lower_m,p.margin
      FROM barrier_jobs a JOIN lasting_panel_runs p USING(site,mode)
        JOIN barrier_sweep c USING(site,mode) WHERE c.trial='recorded';
    CREATE VIEW barrier_record AS
      SELECT b.*,f.sha256 AS sealed FROM barrier_jobs b JOIN files f
      ON f.path='视觉/受阻巡检01/'||b.folder||'/trace.npz' AND f.sha256=b.digest;
    """)
    for name,count in [('jobs',540),('axes',8640),('pairs',180),('reference',450),
             ('sweep',4788),('physics',832),('joints',13312),('record',540)]:
        require(db.execute('SELECT count(*) FROM barrier_'+name).fetchone()==(count,),name)
    require(db.execute("select count(distinct family),count(distinct site) from barrier_pairs").fetchone()==(30,30),'scope')
    require(db.execute("select count(*) from barrier_reference where expected!=geometric").fetchone()==(0,),'oracle')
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
                           (rel,'obstruction',file.stat().st_size,key))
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
                layers=len(used),missions=db.execute("SELECT count(*) FROM barrier_jobs").fetchone()[0],with_queues=sum(f.name=='trace.npz' for f in files),new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
