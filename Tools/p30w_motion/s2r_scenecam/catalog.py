"""Preserve historical identities. Same-world variants join by cohort, site and actual file hash."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/双摄场景01')
KEYS={}
CASES={'空场':'empty','单穿':'front','后向':'back'}
for folder,cols in {
    '核验':dict(**CASES,**{k+'签收':v+'_votes' for k,v in CASES.items()}),
    'intrinsic/正式':{'投影':'pixel','时差影响':'effect','时标':'clock','朝向':'orientation','机身':'mount','视场':'lens'},
    'edge/正式':{'任务':'edges','无效帧':'invalid','反例':'controls'},
    'coast/正式':{'C全程':'c_runs','C制动':'c_stop','C择优':'c_select','C时钟':'c_time','C逐轴':'c_axes',
        'D全程':'d_runs','D分解':'d_slices','D制动':'d_stop','D时钟':'d_time','D汇总':'d_summary',
        'D轮速拆分':'d_split','D逐轴':'d_axes','截断':'prefix','首响应':'initial'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    for tag in CASES.values():
        db.execute(f'CREATE UNIQUE INDEX scenecam_id_{tag} ON scenecam_{tag}(site)')
        db.execute(f'CREATE UNIQUE INDEX scenecam_station_{tag} ON scenecam_{tag}_votes(site,station)')
    for name,tail in [('all',''),('votes','_votes')]:
        tables={k:'scenecam_'+v+tail for k,v in CASES.items()}
        cols={k:[r[1] for r in db.execute('PRAGMA table_info('+t+')')] for k,t in tables.items()}
        all_cols=list(dict.fromkeys(x for fields in cols.values() for x in fields))
        def query(k,t):
            names=[('r.' if col in cols[k] else 'NULL AS ')+f'"{col}"' for col in all_cols]
            return f"SELECT '{k}' AS cohort,"+','.join(names)+f' FROM {t} r'
        db.execute('CREATE VIEW scenecam_'+name+' AS '+ ' UNION ALL '.join(query(k,t) for k,t in tables.items()))
    db.executescript("""
    CREATE VIEW scenecam_patrol AS
        SELECT r.*,w.family,w.label,f.bytes,f.path,j.path AS frames_path,1 AS offline,'REVIEW' AS deployment
        FROM scenecam_all r JOIN jointpatrol_worlds w USING(site)
        JOIN files f ON f.path='视觉/双摄场景01/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        JOIN files j ON j.path='视觉/双摄场景01/'||r.cohort||'/'||r.batch||'/medium/'||r.kind||'/lookout/mask/alert/'||r.site||'-rgb.npz' AND r.rgb=j.sha256
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW scenecam_stations AS
        SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM scenecam_votes v
        JOIN scenecam_patrol r USING(cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE VIEW scenecam_matched AS
        SELECT r.cohort,r.site,r.trace,r.frames_path,r.complete,r.qualified,r.restarts,r.unknown,
               o.trace AS baseline,o.complete AS previous_complete,o.restarts AS previous_restarts
        FROM scenecam_patrol r JOIN jointpatrol_patrol o USING(site,batch,kind)
        WHERE o.cohort='new';
    """)
    require(dict(db.execute('SELECT cohort,count(*) FROM scenecam_patrol GROUP BY cohort'))==dict.fromkeys(CASES,32),'trace joins')
    require(db.execute('SELECT count(*) FROM scenecam_stations').fetchone()==db.execute('SELECT count(*) FROM scenecam_votes').fetchone(),'images')
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM jointpatrol_worlds',(396,)*4),
        ('count(*),sum(complete),sum(unknown),sum(exact_frames) FROM scenecam_matched JOIN scenecam_all USING(cohort,site,trace,complete,unknown)',(96,93,92,862200)),
        ('count(*) FROM scenecam_invalid',(92,)),('count(*) FROM scenecam_pixel',(165,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'scenecam',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='scenecam_'+KEYS[name]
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
              layers=len(used),missions=96,new_layouts=0,layouts=396)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
