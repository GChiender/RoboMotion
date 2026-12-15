"""Extend the immutable simulation catalog with new room and real-data provenance."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/陌生地图01')
CASES={'空场':'empty','单穿':'front','后向':'rear'}
KEYS={'试验/核验/'+k:v for k,v in {'布局':'rooms','路径':'paths','补测':'alternate','几何复核':'incident'}.items()}
for folder,cols in {
    'phase':{'分窗':'windows','汇总':'pairs','覆盖':'coverage','漂移':'drift','跨段':'projection'},
    'clock':{'全程':'inputs','分段':'segments','逐轴':'axes'},
    'optic':{'相位':'offset','逐帧':'frames','同窗':'angles','扫描':'sensitivity'},
    'cadence':{'全程':'rate','分段':'rate_segments','逐轴':'rate_axes','非标准间隔':'cycles'},
}.items():
    for col,key in cols.items():KEYS[folder+'/正式/'+col]=key
for g,name in CASES.items():
    for group,prefix in [('试验',''),('东廊','extra_')]:
        for suffix,key in [('',name),('签收',name+'_votes')]:
            KEYS[group+'/核验/'+g+suffix]=prefix+key

def join(db,suffix,name):
    columns=[]; tables=[]
    for key,tag in CASES.items():
        for root,prefix in [('试验',''),('东廊','extra_')]:
            table='unseen_'+prefix+tag+suffix
            fields=[a[1] for a in db.execute('PRAGMA table_info('+table+')')]
            columns.extend(x for x in fields if x not in columns)
            tables.append((table,root,key,fields))
    statements=[]
    for table,root,key,fields in tables:
        out=[('r.' if x in fields else 'NULL AS ')+f'"{x}"' for x in columns]
        statements.append(f"SELECT '{key}' AS cohort,'{root}' AS variant,"+','.join(out)+f' FROM {table} r')
    db.execute('CREATE VIEW unseen_'+name+' AS '+' UNION ALL '.join(statements))

def views(db):
    join(db,'','all')
    join(db,'_votes','votes')
    db.executescript("""
    CREATE UNIQUE INDEX unseen_site ON unseen_rooms(site);
    CREATE VIEW unseen_worlds AS SELECT * FROM jointpatrol_worlds UNION ALL
        SELECT site,label,family,grid_cm,shape_sha256 FROM unseen_rooms;
    CREATE VIEW unseen_patrol AS
        SELECT r.*,h.family,h.label,h.east,f.bytes,f.path,j.path AS frames_path,a.path AS actuator_path,
               1 AS offline,'REVIEW' AS deployment
        FROM unseen_all r JOIN unseen_rooms h ON h.site=r.site
        JOIN files f ON f.path='视觉/陌生地图01/'||r.variant||'/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        JOIN files j ON j.path='视觉/陌生地图01/'||r.variant||'/'||r.cohort||'/'||r.batch||'/medium/'||r.kind||
            '/lookout/mask/alert/'||r.site||'-rgb.npz' AND r.rgb=j.sha256
        JOIN files a ON a.path=replace(j.path,'mask/alert/'||r.site||'-rgb.npz',r.site||'-stand.npz') AND a.sha256=r.stand
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW unseen_stations AS SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM unseen_votes v
        JOIN unseen_patrol r USING(variant,cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE VIEW unseen_fleet AS SELECT site,family,label,east,count(*) AS scenarios,sum(qualified) AS passed,
        sum(complete) AS finished,sum(unknown) AS bad FROM unseen_patrol WHERE variant='试验' GROUP BY site,family,label,east;
    """)
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM unseen_worlds',(428,)*4),
        ("count(*),count(distinct family),count(distinct site),sum(qualified),sum(unknown) FROM unseen_patrol WHERE variant='试验'",(96,8,32,93,243)),
        ("count(*),sum(qualified),sum(unknown) FROM unseen_patrol WHERE variant='东廊'",(3,3,0)),
        ('count(*) FROM unseen_stations',(294,)),('count(*),sum(passed=3) FROM unseen_fleet WHERE scenarios=3',(32,31)),
        ('count(*) FROM unseen_rate_axes',(152,)),('count(*) FROM unseen_axes',(228,)),('count(*) FROM unseen_frames',(1531,)),
        ('count(*) FROM unseen_rate',(8,)),('count(*) FROM unseen_windows',(810,)),('count(*) FROM unseen_inputs',(12,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'unseen',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='unseen_'+KEYS[name]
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
              layers=len(used),missions=96,new_layouts=32,layouts=428,additional_trials=3)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
