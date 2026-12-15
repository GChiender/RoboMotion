"""Link repeated recoveries and mode timing to the measured input, free rollouts and dual camera scores."""
from contextlib import closing
from pathlib import Path
import tempfile,sqlite3
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/支撑相位01')
KEYS={}
for folder,cols in {
    '连续':{'起点':'starts','静立':'stance','选择':'choice'},
    '评分':{'整段':'runs','逐轴':'axes','停车':'stop','平移':'approach','频差':'phase'},
    '阻抗':{'选择':'fit'},
    '接触':{'整段':'grip','分轴':'motor','步频':'cadence'},
    '时序':{'切换':'edges','灵敏度':'policy'},
    '画面':{'汇总':'camera','逐镜':'by_lens'},
    'entry/正式':{'分段':'pieces','指令':'request','时点':'tick','替代':'alter','条件':'cutoff','边沿':'mode'},
    'slip/正式':{'阶段':'contact','时标':'lag','轮角':'limits','逐帧':'frame','逐轮':'wheel','灵敏度':'sensitivity','支撑':'loads'},
    'optics/正式':{'原帧':'jpeg','范围':'spans','逐对':'pairs','光流':'flow','评分':'optic','跨镜头':'crossview','频率':'spectrum'},
    'resume/正式':{'中断':'mission','代次':'restart'}
}.items():
    for col,key in cols.items():KEYS[folder+'/'+col]=key

def views(db):
    for tag,fields in [('runs','series,lead,trial'),('grip','series,lead,trial'),('policy','lag_us'),
            ('mission','site,phase,duration_ms'),('restart','site,phase,duration_ms,generation'),
            ('camera','source,channel'),('edges','lag_us,event,mode'),('frame','series,source,board_ns')]:
        db.execute(f'CREATE UNIQUE INDEX stride_{tag}_key ON stride_{tag}({fields})')
    db.executescript("""
    CREATE VIEW stride_trials AS
    SELECT 'pose' AS family,series,lead,trial,source,digest,yaw,leg,wheel,gyro,tilt,stop,passed FROM stride_runs
    UNION ALL SELECT 'contact',series,lead,trial,source,digest,yaw,leg,wheel,gyro,tilt,stop,passed FROM stride_grip
    UNION ALL SELECT 'sampling','D12',1750,lag_us,source,digest,yaw,leg,wheel,gyro,tilt,stop,passed FROM stride_policy;
    CREATE VIEW stride_archive AS SELECT a.*,f.path,f.bytes FROM stride_trials a
        JOIN files f ON f.path='视觉/支撑相位01/'||a.source AND f.sha256=a.digest;
    CREATE VIEW stride_evidence AS SELECT t.*,c.samples,c.centered_rmse AS flow_xy,z.centered_rmse AS flow_z
        FROM stride_archive t JOIN stride_camera c USING(source,digest) JOIN stride_camera z USING(source,digest)
        WHERE c.channel='xy' AND z.channel='z' AND c.samples=z.samples;
    CREATE VIEW stride_reconciled AS SELECT m.*,r.previous AS original_trace,r.review_frames AS before_frames
        FROM stride_mission m JOIN response_reconciled r USING(site,phase,duration_ms,pending,cursor,stop_ms,trace);
    CREATE VIEW stride_ledger AS SELECT a.*,m.original_trace,m.trace FROM stride_restart a JOIN stride_reconciled m
        USING(site,phase,duration_ms,pending,cursor)
        WHERE a.duplicate_cursor=a.cursor AND a.duplicate_id=a.pending;
    CREATE VIEW stride_flow_links AS SELECT f.*,p.full_x,p.full_y,p.full_z,p.period_x,p.period_y,p.period_z
        FROM stride_flow f JOIN stride_pairs p USING(event,camera,first,last,a_ns,b_ns) WHERE f.state='ok';
    """)
    for query,expected in [
        ('count(*),sum(passed) FROM stride_archive',(263,0)),
        ('count(*),min(samples),max(samples) FROM stride_evidence',(111,556,556)),
        ('count(*) FROM stride_flow_links',(556,)),
        ('count(*),sum(n),sum(at_limit),sum(high_rate_at_limit) FROM stride_limits WHERE series="D12" and mode="walk"',(4,8156,6831,6494)),
        ('count(*),sum(review_frames),sum(id_matches),sum(permits),sum(new_receipts),sum(executions) FROM stride_reconciled WHERE status="REVIEW" AND device=0',(192,6720,6720,0,0,0)),
        ('count(*),sum(duplicates),sum(conflicts),sum(feedback_blocked),sum(probe_writes),sum(permit) FROM stride_ledger',(1152,2304,1152,1152,0,0)),
        ('count(*) FROM stride_restart a JOIN stride_restart b USING(site,phase,duration_ms) WHERE a.generation+1=b.generation AND b.parent=a.ledger',(960,)),
        ("sum(hits),sum(n) FROM stride_pieces WHERE clock='board' AND variant='from_two' AND part='body'",(2602,2612)),
        ('count(*),sum(aligned) FROM stride_policy',(7,52)),
        ('count(*) FROM stride_motor',(2736,)),
        ('count(*) FROM stride_axes',(2128,)),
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'stride',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='stride_'+KEYS[name]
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
              layers=len(used),runs=263,camera_runs=111,missions=192,restarts=1152,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
