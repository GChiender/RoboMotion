"""Bind new scores to both physical runs, photos, actuator traces and paired controls."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/驻停复核01')
CASES={'空场':'empty','单穿':'front','后向':'back'}
KEYS={}
for folder,cols in {
    '姿态/核验':{'对照':'pairs','余转':'angles','回摆':'holds'},
    'pose/正式':{'任务':'exposures','短段':'forks','触发':'edits','轨迹':'hip_trace','选参':'trials'},
    'real/正式':{'分摊':'modes','场次':'sources','对照':'turns','时钟':'clocks','补段逐轴':'c184'},
    'brake/正式':{'环境':'baseline','闭环':'branches','先导':'pilot'},
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key
OPTIONAL={}
for g,name in CASES.items():
    prefix='姿态/核验/'+g
    KEYS[prefix]=name
    KEYS[prefix+'签收']=name+'_votes'
    OPTIONAL[prefix+'无效']=name+'_invalid'

def join(db,suffix,name):
    union=[]
    names=[]
    for k,v in CASES.items():
        t='still_'+v+suffix
        fields=[a[1] for a in db.execute('PRAGMA table_info('+t+')')]
        names.extend(x for x in fields if x not in names)
    for k,v in CASES.items():
        t='still_'+v+suffix
        fields=[a[1] for a in db.execute('PRAGMA table_info('+t+')')]
        out=[('r.' if x in fields else 'NULL AS ')+f'"{x}"' for x in names]
        union.append(f"SELECT '{k}' AS cohort,"+','.join(out)+f' FROM {t} r')
    db.execute('CREATE VIEW still_'+name+' AS '+ ' UNION ALL '.join(union))

def views(db):
    join(db,'','all')
    join(db,'_votes','votes')
    db.executescript("""
    CREATE UNIQUE INDEX still_pairs_key ON still_pairs(scenario,site);
    CREATE VIEW still_patrol AS
        SELECT r.*,h.family,h.label,h.path AS prior_path,f.bytes,f.path,j.path AS frames_path,a.path AS actuator_path,
               1 AS offline,'REVIEW' AS deployment
        FROM still_all r JOIN lighting_patrol h ON h.cohort=r.cohort AND h.variant='改线' AND
            h.site=r.site AND h.trace=r.reference AND r.route=h.route
        JOIN files f ON f.path='视觉/驻停复核01/姿态/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        JOIN files j ON j.path='视觉/驻停复核01/姿态/'||r.cohort||'/'||r.batch||'/medium/'||r.kind||
            '/lookout/mask/alert/'||r.site||'-rgb.npz' AND r.rgb=j.sha256
        JOIN files a ON a.path=replace(j.path,'mask/alert/'||r.site||'-rgb.npz',r.site||'-stand.npz') AND a.sha256=r.stand
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW still_stations AS
        SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM still_votes v
        JOIN still_patrol r USING(cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE VIEW still_comparison AS
        SELECT v.*,r.family,r.provider,r.prior_path,r.path,r.actuator_path FROM still_pairs v JOIN still_patrol r
        ON v.site=r.site AND v.scenario=r.cohort AND v.old_trace=r.reference AND v.new_trace=r.trace;
    CREATE VIEW still_fleet AS SELECT site,family,label,count(*) AS scenarios,sum(qualified) AS passed,
        sum(old_pass) AS previously_passed,sum(complete) AS finished FROM still_patrol GROUP BY site,family,label;
    """)
    require(db.execute('SELECT count(*) FROM still_stations').fetchone()==db.execute('SELECT count(*) FROM still_votes').fetchone(),'images')
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM jointpatrol_worlds',(396,)*4),
        ('count(*),count(distinct family),count(distinct site),sum(old_pass) FROM still_patrol',(96,8,32,91)),
        ('count(*) FROM still_comparison',(96,)),('count(*) FROM still_fleet WHERE scenarios=3',(32,)),
        ('count(*) FROM still_holds',(64,)),('count(*) FROM still_angles',(4,)),('count(*) FROM still_branches',(160,)),
        ('count(*) FROM still_sources',(9,)),('count(*) FROM still_c184',(19,)),('count(*) FROM still_forks',(28,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'still',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='still_'+(KEYS|OPTIONAL)[name]
                count,columns=table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(set(KEYS)<=used<=set(KEYS)|set(OPTIONAL),'tables incomplete')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            result=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
              csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
              tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
              views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
              layers=len(used),missions=96,new_layouts=0,layouts=396)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
