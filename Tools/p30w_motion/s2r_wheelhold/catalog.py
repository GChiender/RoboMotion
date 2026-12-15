"""Content-addressed patrol and calibration joins over the previous local catalogue."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile
from s2r_frontier.bundle import safe_copy, table, require, check, sha
from .recover import DATABASE as SQLITE

ROOT = Path('视觉/轮速保持01')
SCOPES = ('encoder','mitplant','witness')
KEYS = {'校验/迁移':'summary','校验/首轮':'first','校验/转向':'turn_base','校验/变速/转向/转向':'turn_new',
        '对照/巡检':'runs','对照/逐站':'gate','对照/成绩':'outcome','witness/正式/整图验证':'interlock',
        'mitplant/正式/交叉首动':'mit','encoder/正式/量化边界':'quant'}
PARTS = {'左移':'left','右移':'right','变速/左移':'fit','变速/右移':'transfer'}
for folder,tag in PARTS.items():
    for label,t in [('评估','cal'),('边沿','edges')]:
        KEYS[f'校验/{folder}/{label}']=t+'_'+tag

def tag_for(name):
    return 'wh_'+KEYS.get(name,'data_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    for t in ('cal','edges'):
        query=[]
        for tag in PARTS.values():
            # The fixed setting in the second left grid duplicates its first run.
            skip=" WHERE arm!='loss075_firm'" if tag=='fit' else ""
            query.append(f"SELECT '{tag}' AS subset,* FROM wh_{t}_{tag}"+skip)
        db.execute('CREATE VIEW wh_'+t+' AS '+' UNION ALL '.join(query))
    base=str(ROOT)+'/回场/'
    db.executescript(f"""
    CREATE UNIQUE INDEX wh_site ON wh_runs(arm,site);
    CREATE UNIQUE INDEX wh_pick ON wh_first(clip,arm,phase);
    CREATE UNIQUE INDEX wh_model ON wh_summary(arm,split);
    CREATE VIEW wh_turn AS SELECT * FROM wh_turn_base UNION ALL SELECT * FROM wh_turn_new;
    CREATE VIEW wh_motion AS SELECT a.*,b.real_first,b.sim_first,b.same_first,b.active,b.hit,b.misses,b.false,
        t.pulse,t.start_ns,t."on",t."off",t.state_sha,t.mit_sha,t.se2_sha,t.sensor_sha,t.board_gaps,t.host_gaps
        FROM wh_cal a JOIN wh_first b USING(arm,clip) JOIN station_lateral t USING(clip)
        WHERE t.lead_cutoff_ms=2620 AND b.phase='entry';
    CREATE VIEW wh_patrol AS
        SELECT r.*,p.label,p.family,p.qualified AS original_ok,p.path AS original_path,
               f.path AS full_path,j.path AS full_frames,l.path AS full_review,
               a.path AS full_control,d.path AS full_receipt,1 AS offline,'REVIEW' AS deployment
        FROM wh_runs r JOIN station_patrol p ON p.variant='原路' AND p.site=r.site AND p.trace=r.origin
        CROSS JOIN files f ON f.path='{base}'||r.path AND f.sha256=r.trace
        CROSS JOIN files j ON j.path='{base}'||r.frames_path AND j.sha256=r.rgb
        CROSS JOIN files l ON l.path='{base}'||r.review_path AND l.sha256=r.log
        CROSS JOIN files a ON a.path='{base}'||r.control_path AND a.sha256=r.stand
        CROSS JOIN files d ON d.path='{base}'||r.receipt_path AND d.sha256=r.contact
        WHERE r.device=0 AND p.qualified=1;
    """)
    for query,expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM station_worlds',(500,)*4),
        ('count(*),count(distinct full_path),count(distinct site),count(distinct arm) FROM wh_patrol',(42,42,32,3)),
        ('count(*),count(distinct arm),count(distinct clip) FROM wh_motion',(12,3,4)),
        ('count(*) FROM wh_turn',(6,)),('count(*) FROM wh_cal',(94,)),('count(*) FROM wh_summary',(9,)),
        ('count(*) FROM wh_interlock',(8,)),
        ('count(*) FROM wh_gate g LEFT JOIN wh_patrol p USING(site,arm) WHERE p.trace IS NULL',(0,))]:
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
                           (rel,'wheelhold',file.stat().st_size,key))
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
                layers=len(used),missions=42,new_layouts=0,layouts=500)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
