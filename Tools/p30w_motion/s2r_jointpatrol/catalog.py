"""Index the matched experiments, frames and station acknowledgements alongside the historical layers."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/联合巡检01')
KEYS={}
for folder,cols in {
    '核验':{'原控':'base','纠偏':'lateral','微调':'small','转向':'steer','联合':'combined','旧图':'old','新图':'new',
        '面板':'panels','联合签收':'combined_votes','新图签收':'new_votes','旧图签收':'old_votes','面板签收':'panels_votes',
        '布局':'maps','前后':'changes','折返':'returns','开发':'development','逐图':'sites'},
    'turn/正式':{'全程':'turn','逐轴':'axes','时钟':'clock','制动':'brake','归因':'effect'},
    'optic/正式':{'配对':'cam_pairs','转角':'angles','相位':'phase','视差反例':'parallax'},
    'arrival/正式':{'首站':'first','阶段节点':'nodes','阶段位移':'motion','同位置对照':'controls'},
    'terminal/正式':{'到点几何':'geometry','照片签收':'photos','站点':'stop','逐拍姿态':'pose','驻停监视':'watch'},
    'frames/正式':{'画面':'frames'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    counts=dict(base=6,lateral=6,small=6,steer=6,combined=22,old=24,new=96,panels=8)
    for tag in counts:
        db.execute(f'CREATE UNIQUE INDEX jointpatrol_id_{tag} ON jointpatrol_{tag}(batch,site,kind)')
    for tag in ('combined','old','new','panels'):
        db.execute(f'CREATE UNIQUE INDEX jointpatrol_voter_{tag} ON jointpatrol_{tag}_votes(batch,site,station)')
    for name,tail,tags in [('all','',counts),('votes','_votes',('combined','old','new','panels'))]:
        db.execute('CREATE VIEW jointpatrol_'+name+' AS '+ ' UNION ALL '.join(
            f"SELECT '{tag}' AS cohort,r.* FROM jointpatrol_{tag}{tail} r" for tag in tags))
    db.executescript("""
    CREATE VIEW jointpatrol_worlds AS
        SELECT site,label,family,grid_cm,shape_sha256 FROM earlystop_worlds
        UNION ALL SELECT site,label,family,grid_cm,shape_sha256 FROM jointpatrol_maps;
    CREATE VIEW jointpatrol_patrol AS
        SELECT r.*,w.family,w.label,f.bytes,f.path,1 AS offline,'REVIEW' AS deployment
        FROM jointpatrol_all r JOIN jointpatrol_worlds w USING(site)
        JOIN files f ON f.path='视觉/联合巡检01/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW jointpatrol_stations AS
        SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM jointpatrol_votes v
        JOIN jointpatrol_patrol r USING(cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE VIEW jointpatrol_video AS
        SELECT a.*,r.cohort,r.reason,r.provider,r.path AS track,f.path AS archive FROM jointpatrol_frames a
        JOIN jointpatrol_patrol r ON r.trace=a.trace_sha AND r.source=a.trace AND r.batch=a.batch AND r.site=a.site
        JOIN files f ON f.path='视觉/联合巡检01/'||a.source AND f.sha256=a.exposure_sha AND r.rgb=f.sha256;
    """)
    require(dict(db.execute('SELECT cohort,count(*) FROM jointpatrol_patrol GROUP BY cohort'))==counts,'trace joins')
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM jointpatrol_worlds',(396,)*4),
        ('count(*),sum(alarm_signed) FROM jointpatrol_stations',(313,2)),
        ('count(*),sum(saved_pairs),sum(arrived),sum(observed) FROM jointpatrol_video',(128,409594,409452,409339)),
        ('count(*) FROM jointpatrol_turn',(23,)),('count(*) FROM jointpatrol_cam_pairs',(707,)),
        ('count(*) FROM jointpatrol_changes',(24,)),('count(*) FROM jointpatrol_returns',(32,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'jointpatrol',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='jointpatrol_'+KEYS[name]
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
              layers=len(used),missions=174,new_layouts=32,layouts=396)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
