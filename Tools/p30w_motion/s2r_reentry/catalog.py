"""Read-only derivative of verified simulation sources with agent, perception and physical clocks."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/转向再入01')
KEYS={}
for folder,cols in {

    '核验':{'主组':'runs','先导':'pilot','留出':'held','突现':'abrupt','布局':'maps','短段':'short'},
    'brake/正式':{'全量对照':'braking','全量轨迹':'transitions','全量分组':'splits','退化停点':'losses',
        '停点':'stops','轨迹':'initial_traces','对照':'initial_pairs'},
    'vision/正式':{'观测':'vision','时段':'periods'},
    'support/正式':{'窗口':'support','相位':'phases','搜索':'sweep'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    tables=dict(runs=48,pilot=12,abrupt=8,held=40,short=28)
    for tag in tables:
        db.execute('CREATE UNIQUE INDEX reentry_id_'+tag+' ON reentry_'+tag+'(batch,site,kind)')
    db.execute('CREATE UNIQUE INDEX reentry_brake_id ON reentry_transitions(site,kind,mode)')
    db.execute('CREATE VIEW reentry_all AS '+ ' UNION ALL '.join(
        f"SELECT '{tag}' AS cohort,r.* FROM reentry_{tag} r" for tag in tables))
    db.executescript("""
    CREATE VIEW reentry_worlds AS
        SELECT site,label,family,grid_cm,shape_sha256 FROM clearview_history
        UNION ALL SELECT site,label,family,grid_cm,shape_sha256 FROM reentry_maps;
    CREATE VIEW reentry_patrol AS
        SELECT r.*,w.family,w.label,f.bytes,f.path,1 AS offline,'REVIEW' AS deployment
        FROM reentry_all r JOIN reentry_worlds w USING(site)
        JOIN files f ON f.path='视觉/转向再入01/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json')
           AND c.sha256=r.case_sha
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW reentry_pairs AS
        SELECT r.*,b.passed AS old_passed,b.trace AS old_trace,b.complete AS old_complete,
               b.body_overlap_ms AS old_overlap,b.strict500 AS old_strict500,b.body_fixed_ms AS old_body_ms
        FROM reentry_patrol r JOIN reentry_patrol b USING(cohort,site,kind)
        WHERE r.cohort IN ('runs','held') AND r.mode='forecast' AND b.mode='reference'
            AND replace(r.batch,'forecast','reference')=b.batch;
    CREATE VIEW reentry_brakes AS
        SELECT r.*,f.path FROM reentry_transitions r JOIN files f ON f.sha256=r.trace
        AND f.path=(CASE WHEN r.mode='base' THEN '视觉/接近视野01/'
            WHEN r.split='pilot' THEN '视觉/转向再入01/brake/'
            ELSE '视觉/转向再入01/brake/扩展/' END)||r.source;
    """)
    require(dict(db.execute('SELECT cohort,count(*) FROM reentry_patrol GROUP BY cohort'))==tables,'all trace joins')
    for query,expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM reentry_worlds',(360,360,360,360)),
        ('count(*) FROM reentry_pairs',(40,)),('count(*) FROM reentry_brakes',(192,)),
        ('count(*) FROM reentry_braking',(96,)),('count(*) FROM reentry_vision',(224,)),
        ('count(*) FROM reentry_support',(448,)),('count(*) FROM reentry_sweep',(1450,))]:
        actual=db.execute('SELECT '+query).fetchone()
        require(actual==expected,query+str(actual))

def build(o,old,out,digest):
    src=o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==digest,'source integrity')
    files=check(src)
    files[src/'SHA256SUMS']=digest
    with tempfile.TemporaryDirectory(dir=out) as d:
        part=Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db,db:
            used=set()
            for file,key in sorted(files.items()):
                rel=file.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'reentry',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='reentry_'+KEYS[name]
                count,columns=table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(used==set(KEYS),'tables incomplete')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            result=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
              csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
              tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
              views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
              layers=len(used),missions=136,brake=96,paired=40,new_layouts=8,layouts=360)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
