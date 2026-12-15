"""Index the two arms separately; never join runs on just site or trace hash."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/双摄光照01')
CASES={'空场':'empty','单穿':'front','后向':'back'}
MODES={'原路':'lit','改线':'shift'}
KEYS={}
for folder,cols in {
    '核验':{'逐条':'comparisons','逐图':'world_summary','频率':'rates'},
    'approach/正式':{'到点':'arrival','动作':'action','对照':'bound','监视':'drift','站稳':'settled_action','逐拍':'command_ticks'},
    'motion/正式':{'对齐':'sync','覆盖':'coverage','原频':'original_rates','长段':'run_images'},
    'real/正式':{'原帧':'frames','覆盖':'span','实录':'real','持续':'segments','注入':'masks'},
    'guard/正式':{'逐帧':'candidate','实录':'observations','仿真':'synthetic','片段':'sequences','探针':'probes'},
    'settle/正式':{'环境':'stillness','分支':'physics','逐拍':'intervals','超限':'rebounds'},
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key
OPTIONAL={}
for label,mode in MODES.items():
    for g,name in CASES.items():
        prefix=('改线/' if mode=='shift' else '')+'核验/'+g
        tag=mode+'_'+name
        KEYS[prefix]=tag
        KEYS[prefix+'签收']=tag+'_votes'
        OPTIONAL[prefix+'无效']=tag+'_invalid'

def join(db,suffix,name):
    tables={(k,g):'lighting_'+v+'_'+tag+suffix for g,tag in CASES.items() for k,v in MODES.items()}
    cols={k:[r[1] for r in db.execute('PRAGMA table_info('+t+')')] for k,t in tables.items()}
    names=list(dict.fromkeys(x for fields in cols.values() for x in fields))
    union=[]
    for k,tab in tables.items():
        outputs=[('r.' if col in cols[k] else 'NULL AS ')+f'"{col}"' for col in names]
        union.append(f"SELECT '{k[0]}' AS variant,'{k[1]}' AS cohort,"+','.join(outputs)+f' FROM {tab} r')
    db.execute('CREATE VIEW lighting_'+name+' AS '+ ' UNION ALL '.join(union))

def views(db):
    join(db,'','all')
    join(db,'_votes','votes')
    db.executescript("""
    CREATE UNIQUE INDEX lighting_guard_key ON lighting_candidate(camera,board_ns);
    CREATE UNIQUE INDEX lighting_pairs_key ON lighting_comparisons(scenario,site);
    CREATE VIEW lighting_patrol AS
        SELECT r.*,w.family,w.label,f.bytes,f.path,j.path AS frames_path,1 AS offline,'REVIEW' AS deployment
        FROM lighting_all r JOIN jointpatrol_worlds w USING(site)
        JOIN files f ON f.path='视觉/双摄光照01/'||CASE WHEN r.variant='改线' THEN '改线/' ELSE '' END||r.source AND f.sha256=r.trace
        JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        JOIN files j ON j.path='视觉/双摄光照01/'||CASE WHEN r.variant='改线' THEN '改线/' ELSE '' END||
           r.cohort||'/'||r.batch||'/medium/'||r.kind||'/lookout/mask/alert/'||r.site||'-rgb.npz' AND r.rgb=j.sha256
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW lighting_stations AS
        SELECT v.*,r.reason,r.provider,r.path,f.path AS photo FROM lighting_votes v
        JOIN lighting_patrol r USING(variant,cohort,site,batch,trace)
        JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image;
    CREATE UNIQUE INDEX lighting_sync_key ON lighting_sync(camera,board_ns);
    CREATE VIEW lighting_real_motion AS
        SELECT s.*,c.probe FROM lighting_sync s JOIN lighting_candidate c
             USING(camera,board_ns,jpeg_sha256,seq,old,candidate) WHERE c.event LIKE 'D%';
    CREATE VIEW lighting_three_way AS
        SELECT c.*,a.path AS base_file,b.path AS lit_file,d.path AS new_file
        FROM lighting_comparisons c
        JOIN scenecam_patrol a ON c.site=a.site AND c.scenario=a.cohort AND a.trace=c.base_trace
        JOIN lighting_patrol b ON c.site=b.site AND c.scenario=b.cohort AND b.trace=c.lit_trace AND b.variant='原路'
        JOIN lighting_patrol d ON c.site=d.site AND c.scenario=d.cohort AND d.trace=c.new_trace AND d.variant='改线';
    """)
    require(db.execute('SELECT count(*) FROM lighting_stations').fetchone()==db.execute('SELECT count(*) FROM lighting_votes').fetchone(),'images')
    for q,n in [('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM jointpatrol_worlds',(396,)*4),
        ('count(*),count(distinct family),count(distinct site) FROM lighting_patrol',(192,8,32)),
        ('count(*) FROM lighting_three_way',(96,)),
        ('count(*),sum(three),sum(strict) FROM lighting_real_motion',(10602,10600,10598)),('count(*) FROM lighting_physics',(160,)),
        ('count(*),sum(old=1),sum(old=2),sum(added) FROM lighting_candidate WHERE event LIKE "D%"',(10602,5,408,6))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'lighting',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='lighting_'+(KEYS|OPTIONAL)[name]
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
              layers=len(used),missions=192,new_layouts=0,layouts=396)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
