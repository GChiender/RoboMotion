"""Read-only derivative of verified simulation sources with agent, perception and physical clocks."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/路口预警01')
KEYS={}
for folder,cols in {
    '核验':{'任务':'runs','地图':'maps'},
    '回执':{'调度':'agent','站点':'panel'},
    'hazard/正式':{'入区':'gates','首次':'prior'},
    'vision/正式':{'预警':'camera','事件':'events','中速':'medium','中速扩展':'extra'},
    'tread/正式':{'开发排序':'rank','轮面':'grip','轮面逐轴':'axes','轮面停车':'stops'},
    'settle/正式':{'对照':'compare','轨迹':'blend'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    for tag,fields in [('runs','batch,name,site,kind'),('agent','batch,name,site,kind'),
            ('prior','batch,site,kind'),('gates','batch,site,kind,event'),('panel','batch,name,site,kind,station'),
            ('maps','site'),('grip','series,lead,trial'),('compare','site,kind')]:
        db.execute('CREATE UNIQUE INDEX approach3d_id_'+tag+' ON approach3d_'+tag+'('+fields+')')
    db.executescript("""
    CREATE VIEW approach3d_patrol AS
        SELECT r.*,w.family,w.label,m.provider,m.offline,m.outcome,m.ack,m.pictures,m.route
        FROM approach3d_runs r JOIN approach3d_agent m USING(batch,name,site,kind,trace)
        JOIN coasting_worlds w USING(site) JOIN files f
        ON f.path='视觉/路口预警01/'||r.source AND f.sha256=r.trace
        WHERE m.offline=1 AND r.device=0 AND m.device=0 AND m.ack=r.signed;
    CREATE VIEW approach3d_photos AS
        SELECT u.*,p.provider,p.reason FROM approach3d_panel u JOIN approach3d_patrol p USING(batch,name,site,kind,trace)
        JOIN files f ON f.path='视觉/路口预警01/'||u.source AND f.sha256=u.digest;
    CREATE VIEW approach3d_earlier AS
        SELECT r.*,v.deadline_ms,v.all500,v.still500,v.upstream_500 FROM lookahead_runs r
        JOIN approach3d_prior a USING(batch,site,kind,trace,source)
        JOIN approach3d_gates v USING(batch,site,kind) WHERE v.event=1;
    CREATE VIEW approach3d_pair AS
        SELECT p.*,b.trace AS old_trace,b.still500 AS baseline_still,b.all500 AS baseline_pre,
          b.upstream_500 AS baseline_upstream,b.entry_ms AS baseline_entry,b.reason AS baseline_reason
        FROM approach3d_patrol p JOIN approach3d_earlier b USING(site,kind)
        WHERE p.name='medium' AND b.batch=CASE WHEN p.batch='standard' THEN 'original' ELSE p.batch||'-wait' END;
    CREATE VIEW approach3d_warning AS
        WITH frames AS (SELECT * FROM approach3d_medium UNION ALL SELECT * FROM approach3d_extra)
        SELECT site,side,MIN(delivery_ms) AS first_ms FROM frames WHERE warning=1 AND quality='ok' GROUP BY site,side;
    CREATE VIEW approach3d_observed AS
        SELECT p.*,w.first_ms,p.appearance_ms-1648+w.first_ms AS expected_ms
        FROM approach3d_patrol p JOIN approach3d_warning w USING(site)
        WHERE p.name='medium' AND p.kind=CASE w.side WHEN -1 THEN 'avoid_left' ELSE 'avoid_right' END;
    CREATE VIEW approach3d_stoptest AS
        SELECT p.site,p.kind,p.reason AS base_reason,p.trace AS original,c.reason,c.trace,c.passed
        FROM approach3d_patrol p JOIN approach3d_compare c USING(site,kind)
        WHERE p.batch='standard' AND p.name='medium' AND p.trace=c.baseline;
    """)
    for query,expected in [
        ('count(*),count(distinct site),count(distinct family) FROM approach3d_patrol',(232,32,8)),
        ('count(*) FROM approach3d_photos',(db.execute('SELECT count(*) FROM approach3d_panel').fetchone()[0],)),
        ('count(*) FROM approach3d_maps WHERE status="REVIEW" AND device=0',(32,)),
        ('count(*),sum(passed),sum(steps) FROM approach3d_grip',(46,0,1972800)),
        ('count(*) FROM approach3d_axes',(874,)),
        ('count(*) FROM approach3d_stops',(64,)),
        ('count(*),sum(ideal_lead_ms=0),sum(missing_ms>0) FROM approach3d_prior',(32,20,32)),
        ('count(*),sum(still500),sum(all500) FROM approach3d_earlier',(32,12,0)),
        ('count(*),sum(baseline_still) FROM approach3d_pair',(32,12)),
        ('count(*) FROM approach3d_camera',(17920,)),
        ('count(*),sum(early),sum(missed) FROM approach3d_events WHERE phase="approach"',(80,36,20)),
        ('count(*),min(first_ms),max(first_ms) FROM approach3d_warning',(64,230,230)),
        ('count(*) FROM approach3d_observed WHERE warning_ms-expected_ms BETWEEN 0 AND 19',(88,)),
        ('count(*) FROM approach3d_stoptest',(6,)),
        ('count(*) FROM coasting_worlds',(352,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'crossing',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='approach3d_'+KEYS[name]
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
              layers=len(used),runs=46,missions=232,medium_3d_layouts=32,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
