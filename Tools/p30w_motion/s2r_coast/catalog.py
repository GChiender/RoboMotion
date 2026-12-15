"""Extend the sealed sweep database with layout, control and timing evidence."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='276e640e10a1129df2b71d0ca7cb7392bf0660165d9ebd0a5779f3220d1d1f60'
ROOT=Path('视觉/余转与预警01')
KEYS={}
SCORES={'核验/standard':5,'核验/buffer':43,'核验/straight':32,'核验/pulse':32,
        '早核/standard':5,'早核/buffer':21,'早核/new':32}
def prefix(key):
    return 'coast_'+('early_' if key.startswith('早核') else '')+key.split('/')[1]+'_'

for phase in SCORES:
    for name,key in zip(['任务','签收','点检','时序','入区'],['jobs','steps','photos','ticks','entries']):
        if phase.endswith('buffer') or key!='entries':KEYS[phase+'/'+name]=prefix(phase)[6:]+key
for path,cols in {
    '汇总':{'分组':'groups','调度':'dispatch','积分':'scored','全组':'incumbent','配对':'pairs','跨步':'transition'},
    '地图':{'目录':'atlas','布局':'sites','分段':'segments'},
    '筛查':{'筛查':'screen','反事实':'hypotheses'},
    '逐拍':{'逐项':'clock','补偿':'pulses','基线假设':'nominal_hypotheses'},
    '预测':{'逐项':'predict','补偿':'early_pulses'},
    'fresh/正式':{'恢复':'reconnect','故障':'faults','时标反例':'stamp','汇总':'freshness','逐对':'frames'},
    'lead/正式':{'旧例':'onset','短窗':'short'},
    'load/正式':{'力矩分项':'torque','各轮':'forces','后续四段':'follow','接触初态':'initial','轨迹':'pose',
        '逐轴':'joints','静力估计':'static','静立组力矩':'quiet_torque','静立组对比':'quiet'}
}.items():
    for col,key in cols.items():KEYS[path+'/'+col]=key


def views(db):
    for phase,n in SCORES.items():
        pre=prefix(phase)
        for table,fields in [('jobs','site,kind'),('ticks','site,kind,t')]:
            db.execute(f'CREATE UNIQUE INDEX {pre}{table}_key ON {pre}{table}({fields})')
        sql=f"""SELECT count(*) FROM {pre}jobs a JOIN
          (SELECT site,kind,sum(overlap_ms) ms,sum(graph_overlap_ms) h,count(*) n
            FROM {pre}ticks GROUP BY 1,2) b USING(site,kind)
           WHERE a.overlap_ms=b.ms AND a.high_ms=b.h AND a.horizon_ms=20*b.n"""
        require(db.execute(sql).fetchone()==(n,),'time balance '+phase)
    db.executescript("""
    CREATE UNIQUE INDEX coast_schedule ON coast_dispatch(site);
    CREATE UNIQUE INDEX coast_grid ON coast_atlas(grid_cm);
    CREATE UNIQUE INDEX coast_arms ON coast_scored(strategy,plan,site,kind);
    CREATE UNIQUE INDEX coast_seed ON coast_initial(series,arm);
    CREATE VIEW coast_worlds AS SELECT a.* FROM coast_atlas a JOIN
        (SELECT site,label,family,grid_cm FROM sweep_worlds UNION ALL SELECT site,label,family,grid_cm FROM coast_sites)
         USING(site,label,family,grid_cm) JOIN files f ON f.path=a.source;
    CREATE VIEW coast_runs AS SELECT j.*,r.label AS scene,r.family,f.path FROM coast_scored j
       JOIN coast_worlds r USING(site)
       JOIN files f ON f.path='视觉/余转与预警01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW coast_full AS SELECT a.*,b.path FROM coast_incumbent a JOIN files b
       ON b.path=a.source AND b.sha256=a.trace JOIN sweep_runs s USING(site,kind,plan)
       WHERE a.reference=s.trace;
    CREATE VIEW coast_pairs_review AS SELECT p.*,a.path AS before_path,b.path AS after_path
       FROM coast_pairs p JOIN
       (SELECT site,kind,plan,trace,path FROM sweep_runs UNION ALL SELECT site,kind,plan,trace,path
       FROM coast_runs WHERE strategy='straight') a USING(site,kind,plan)
       JOIN coast_runs b USING(site,kind,plan,strategy) WHERE p.old_trace=a.trace AND p.trace=b.trace;
    CREATE VIEW coast_contact AS SELECT t.*,f.path FROM coast_initial t JOIN files f
         ON f.path='视觉/余转与预警01/load/正式/'||t.series||'_'||t.arm||'.npz' AND f.sha256=t.trace;
    CREATE VIEW coast_windows AS SELECT t.*,f.path FROM coast_short t JOIN files f
         ON f.sha256=t.trace AND instr(f.path,'视觉/余转与预警01/lead/实录/'||t.trial||'/')=1
         AND f.path LIKE '%/trace.npz';
    """)
    for sql,expected in [
        ('SELECT count(*),count(distinct family),count(distinct grid_cm) FROM coast_worlds',(320,107,320)),
        ('SELECT count(*),sum(device),count(scene) FROM coast_runs',(170,0,170)),
        ('SELECT count(*),sum(rerun),sum(strict),sum(chosen) FROM coast_full',(256,48,255,191)),
        ('SELECT count(*),sum(approved),sum(device) FROM coast_dispatch',(64,0,0)),
        ('SELECT count(*) FROM coast_pairs_review',(138,)),
        ('SELECT count(*) FROM coast_contact',(59,)),
        ('SELECT count(*),sum(passed) FROM coast_windows',(128,24))]:
        actual=db.execute(sql).fetchone()
        require(actual==expected,'view '+sql+' '+str(actual))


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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'coast',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='coast_'+KEYS[name]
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
              layers=len(used),runs=170,short_runs=128,replays=59,layouts=320)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
