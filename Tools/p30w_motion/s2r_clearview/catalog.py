"""Read-only derivative of verified simulation sources with agent, perception and physical clocks."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/接近视野01')
KEYS={}
for folder,cols in {

    '核验':{'任务':'runs','地图':'maps','调度':'agent','站点':'panel','先导':'pilot','相位':'phase'},
    '平面投影':{'成像':'flat'},
    '深度联动':{'成像':'slope'},
    '低障联动':{'成像':'short'},
    '跟踪联动':{'成像':'track'},
    'camera/正式':{'观测':'camera','时段':'camera_times'},
    'depth/正式':{'观测':'depth','时段':'depth_times'},
    'low/正式':{'观测':'low'},
    'rate/正式':{'总表':'power','分时':'intervals','真机指令估计':'effort','逐轴':'axes','开发排序':'rank','停车':'stops'},
    'load/正式':{'actuator':'actuator','comparison':'comparison','support':'support'},
    'atlas/正式':{'地图':'atlas','同条件':'uniform'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    for tag,fields in [('runs','batch,name,site,kind'),('agent','batch,name,site,kind'),
            ('phase','batch,site,kind'),('panel','batch,name,site,kind,station'),
            ('atlas','site'),('uniform','site'),('maps','site'),('power','series,lead,trial'),
            ('depth','site,kind,deg,target,detector'),('slope','site,kind,deg,detector')]:
        db.execute('CREATE UNIQUE INDEX clearview_id_'+tag+' ON clearview_'+tag+'('+fields+')')
    db.executescript("""
    CREATE VIEW clearview_patrol AS
        SELECT r.*,w.family,w.label,m.provider,m.offline,m.outcome,m.ack,m.pictures,m.route
        FROM clearview_runs r JOIN clearview_agent m USING(batch,name,site,kind,trace)
        JOIN coasting_worlds w USING(site) JOIN files f
        ON f.path='视觉/接近视野01/'||r.source AND f.sha256=r.trace
        WHERE m.offline=1 AND r.device=0 AND m.device=0 AND m.ack=r.signed;
    CREATE VIEW clearview_restart AS
        SELECT r.*,w.family,w.label,m.provider,m.offline,m.outcome,m.ack,m.pictures,m.route
        FROM clearview_phase r JOIN clearview_agent m USING(batch,name,site,kind,trace)
        JOIN coasting_worlds w USING(site) JOIN files f ON f.path='视觉/接近视野01/'||r.source AND f.sha256=r.trace
        WHERE m.offline=1 AND r.device=0 AND m.device=0 AND m.ack=r.signed;
    CREATE VIEW clearview_photos AS
        SELECT u.*,m.provider,m.outcome FROM clearview_panel u JOIN clearview_agent m USING(batch,name,site,kind,trace)
        JOIN files f ON f.path='视觉/接近视野01/'||u.source AND f.sha256=u.digest;
    CREATE VIEW clearview_pair AS
        SELECT p.*,b.reason AS previous_reason,b.passed AS previous_pass,b.complete AS previous_complete,
               b.strict500 AS previous_screen,b.entry_ms AS previous_entry,b.body_overlap_ms AS previous_overlap,
               b.body_fixed_ms AS previous_lead,b.end_ms AS previous_end
        FROM clearview_patrol p JOIN approach3d_patrol b USING(batch,name,site,kind) WHERE b.trace=p.baseline;
    CREATE VIEW clearview_render AS
        SELECT p.*,f.bytes FROM (SELECT * FROM clearview_slope UNION ALL SELECT * FROM clearview_short UNION ALL SELECT * FROM clearview_track) p JOIN files f ON f.path='视觉/接近视野01/'||p.source AND f.sha256=p.trace;
    CREATE VIEW clearview_history AS
        SELECT a.*,f.bytes FROM clearview_atlas a JOIN files f ON f.path=a.source AND f.sha256=a.trace
        JOIN coasting_worlds w USING(site,grid_cm,family);
    """)
    for query,expected in [
        ('count(*),count(distinct site),count(distinct family) FROM clearview_pair',(160,32,8)),
        ('count(*) FROM clearview_photos',(db.execute('SELECT count(*) FROM clearview_panel').fetchone()[0],)),
        ('count(*) FROM clearview_maps WHERE status="REVIEW" AND device=0',(32,)),
        ('count(*) FROM clearview_restart',(48,)),
        ('count(*) FROM clearview_render',(30,)),
        ('count(*),sum(passed) FROM clearview_power',(54,0)),
        ('count(*) FROM clearview_actuator',(512,)),
        ('count(*) FROM clearview_depth',(960,)),
        ('count(*) FROM clearview_camera',(640,)),
        ('count(*),count(distinct grid_cm),count(distinct shape_sha256) FROM clearview_history',(352,352,352)),
        ('count(*),sum(complete) FROM clearview_uniform',(92,88)),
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'clearview',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='clearview_'+KEYS[name]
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
              layers=len(used),runs=54,missions=160,phase=48,live=40,pilot=12,medium_3d_layouts=32,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
