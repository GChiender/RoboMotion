"""Read-only derivative of verified simulations. Include cross-checks for decisions and station evidence."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/预警撤权01')
KEYS={}
for folder,cols in {
    '核验':{'原段':'relay','短段':'short','突现':'abrupt','面板':'panels','新图':'new','净空':'delay','签收':'votes',
          '前后':'changes','折返':'returns','布局':'maps'},
    'turn/正式':{'分支':'turn','轮轴':'wheels','贡献':'effects','陀螺':'gyro'},
    'panel/正式':{'历史':'photos','观测':'images','损坏':'damaged'},
    'coast/正式':{'关键停点':'stops','分层':'bands','历史停点':'history','历史配对':'pairs','轨迹':'initial','首个分歧':'first'},
    'split/正式':{'逐任务':'split','逐图':'sites','分组':'groups','失败停点':'failures'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    tables=dict(relay=24,short=24,abrupt=8,new=36,delay=20,panels=40)
    for tag in tables:
        db.execute('CREATE UNIQUE INDEX earlystop_id_'+tag+' ON earlystop_'+tag+'(batch,site,kind)')
    db.execute('CREATE UNIQUE INDEX earlystop_voter_id ON earlystop_votes(batch,site,station)')
    db.execute('CREATE VIEW earlystop_all AS '+ ' UNION ALL '.join(
        f"SELECT '{tag}' AS cohort,r.* FROM earlystop_{tag} r" for tag in tables))
    db.executescript("""
    CREATE VIEW earlystop_worlds AS
        SELECT site,label,family,grid_cm,shape_sha256 FROM reentry_worlds
        UNION ALL SELECT site,label,family,grid_cm,shape_sha256 FROM earlystop_maps;
    CREATE VIEW earlystop_patrol AS
        SELECT r.*,w.family,w.label,f.bytes,f.path,1 AS offline,'REVIEW' AS deployment
        FROM earlystop_all r JOIN earlystop_worlds w USING(site)
        JOIN files f ON f.path='视觉/预警撤权01/'||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW earlystop_stations AS
        SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM earlystop_votes v
        JOIN earlystop_patrol r USING(site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image
        WHERE r.cohort='panels';
    CREATE VIEW earlystop_parking AS
        SELECT r.*,f.path,w.label,w.family FROM earlystop_split r
        JOIN earlystop_worlds w USING(site)
        JOIN files f ON f.path='视觉/预警撤权01/'||r.source AND f.sha256=r.split_trace;
    """)
    require(dict(db.execute('SELECT cohort,count(*) FROM earlystop_patrol GROUP BY cohort'))==tables,'trace joins')
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM earlystop_worlds',(364,)*4),
            ('count(*) FROM earlystop_stations',(96,)),('count(*) FROM earlystop_parking',(96,)),
            ('count(*) FROM earlystop_turn',(256,)),('count(*) FROM earlystop_images',(1944,)),
            ('count(*) FROM earlystop_changes',(76,)),('count(*) FROM earlystop_returns',(24,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'earlystop',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='earlystop_'+KEYS[name]
                count,columns=table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(not (set(KEYS)-used-{'split/正式/失败停点'}),'tables incomplete')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            result=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
              csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
              tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
              views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
              layers=len(used),missions=152,brake=100,paired=100,new_layouts=4,layouts=364)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
