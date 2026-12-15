"""Extend the immutable simulation catalog with new room and real-data provenance."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/巡检预判01')
CASES={'空场':'empty','单穿':'front','后向':'rear'}
KEYS={'判读/进站':'approach','判读/布局':'rooms','判读/对照':'choices','补测/核验/单穿':'probe','补测/核验/单穿签收':'probe_votes'}
for folder,cols in {
    'phase':{'全程':'inputs','持续':'steady','换向':'direction','相位':'timing','逐轴':'axes'},
    'contact':{'全程':'contact','逐轴':'wheel','触地':'touch','承重分层':'support','相对高度':'height','步态':'gait','静态':'static'},
    'panel':{'任务':'tickets','同图':'replay','故障':'faults','逐站':'panels'},
    'localize':{'匹配':'coarse','精化':'fine','评分':'location'},
    'arrival':{'停靠':'arrival','差异':'delta'},
}.items():
    for col,key in cols.items():KEYS[folder+'/正式/'+col]=key
for g,name in CASES.items():
    for group,prefix in [('原路',''),('预判','extra_')]:
        for suffix,key in [('',name),('签收',name+'_votes')]:
            KEYS[group+'/核验/'+g+suffix]=prefix+key

def join(db,suffix,name):
    columns=[]; tables=[]
    for key,tag in CASES.items():
        for root,prefix in [('原路',''),('预判','extra_')]:
            table='foresight_'+prefix+tag+suffix
            fields=[a[1] for a in db.execute('PRAGMA table_info('+table+')')]
            columns.extend(x for x in fields if x not in columns)
            tables.append((table,root,key,fields))
    tables.append(('foresight_probe'+suffix,'补测','单穿',
        [a[1] for a in db.execute('PRAGMA table_info(foresight_probe'+suffix+')')]))
    statements=[]
    for table,root,key,fields in tables:
        out=[('r.' if x in fields else 'NULL AS ')+f'"{x}"' for x in columns]
        statements.append(f"SELECT '{key}' AS cohort,'{root}' AS variant,"+','.join(out)+f' FROM {table} r')
    db.execute('CREATE VIEW foresight_'+name+' AS '+' UNION ALL '.join(statements))

def views(db):
    join(db,'','all')
    join(db,'_votes','votes')
    db.executescript("""
    CREATE UNIQUE INDEX foresight_site ON foresight_rooms(site);
    CREATE VIEW foresight_worlds AS SELECT * FROM unseen_worlds UNION ALL
        SELECT site,label,family,grid_cm,shape_sha256 FROM foresight_rooms;
    CREATE VIEW foresight_patrol AS
        SELECT r.*,h.family,h.label,h.east,f.bytes,f.path,j.path AS frames_path,a.path AS actuator_path,
               1 AS offline,'REVIEW' AS deployment
        FROM foresight_all r JOIN foresight_rooms h ON h.site=r.site
        JOIN files f ON f.path='视觉/巡检预判01/'||r.variant||'/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        JOIN files j ON j.path='视觉/巡检预判01/'||r.variant||'/'||r.cohort||'/'||r.batch||'/medium/'||r.kind||
            '/lookout/mask/alert/'||r.site||'-rgb.npz' AND r.rgb=j.sha256
        JOIN files a ON a.path=replace(j.path,'mask/alert/'||r.site||'-rgb.npz',r.site||'-stand.npz') AND a.sha256=r.stand
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW foresight_stations AS SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM foresight_votes v
        JOIN foresight_patrol r USING(variant,cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE VIEW foresight_selected AS SELECT c.*,r.provider,r.path,r.frames_path,r.actuator_path,r.panels,r.wall_m,
        'REVIEW' AS deployment FROM foresight_choices c LEFT JOIN foresight_patrol r
        ON r.site=c.site AND r.cohort=c.scenario AND r.trace=c.selected_hash
        AND r.variant=CASE c.decision WHEN 'EAST' THEN '预判' WHEN 'ORIGINAL' THEN '原路' END;
    CREATE VIEW foresight_fleet AS SELECT site,decision,cohort,count(*) AS scenarios,sum(original) AS baseline,
        sum(selected) AS passed,sum(decision='REVIEW') AS withheld FROM foresight_selected GROUP BY site,decision,cohort;
    """)
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM foresight_worlds',(468,)*4),
        ("count(*),count(distinct family),count(distinct site) FROM foresight_patrol WHERE variant='原路'",(120,8,40)),
        ("count(*) FROM foresight_patrol WHERE variant='预判'",(18,)),("count(*) FROM foresight_patrol WHERE variant='补测'",(2,)),
        ("count(*),count(path) FROM foresight_selected",(120,114)),
        ("count(*) FROM foresight_stations",(db.execute('SELECT count(*) FROM foresight_votes').fetchone()[0],)),
        ('count(*) FROM foresight_fleet WHERE scenarios=3',(40,)),('count(*) FROM foresight_axes',(304,)),
        ('count(*) FROM foresight_wheel',(114,)),('count(*) FROM foresight_location',(33,)),('count(*) FROM foresight_panels',(301,)),
        ('count(*) FROM foresight_support',(324,)),('count(*) FROM foresight_inputs',(16,))]:
        res=db.execute('SELECT '+q).fetchone()
        require(res==n,q+str(res))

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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'foresight',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='foresight_'+KEYS[name]
                count,columns=table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(set(KEYS)==used,'tables incomplete')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            result=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
              csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
              tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
              views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
              layers=len(used),missions=120,new_layouts=40,layouts=468,additional_trials=20)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
