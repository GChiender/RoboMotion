"""Join actuation evidence to policy timing, source digests and pending mission identifiers."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/执行器响应01')
KEYS={}
for folder,names in {
    '自由':{'轨迹':'tracks','关节':'motor_axes','切换':'motions','排序':'ranks'},
    '整段':{'选择':'roll_choice'},'短窗':{'选择':'local_choice'},
    '局部':{'初态':'start','预测':'predict','排序':'pred_rank','逐轴':'pred_axes'},
    '读数':{'轨迹':'sensor','关节':'sens_axes','切换':'sens_stop'},
    '保持':{'策略':'fixed','时点':'packets'},'前缀':{'诊断':'policy','选择':'clock'},
    '周期':{'预估':'plan'},
    '复核':{'轨迹':'timing','逐轴':'time_axes','切换':'time_stop','命中':'cadence'},
    'drive/正式':{'来源':'inputs','分组':'grouped','系数':'scales','逐轴':'effort','旧式':'legacy','时序':'lag','速度':'velocity'},
    'renew/正式':{'恢复':'restart','常规':'normal','异常':'refusal'},
    'cycle/正式':{'分解':'decomposition','汇总':'bands','敏感性':'sensitivity','频率':'frequency','阶段':'parts'}
}.items():
    for col,key in names.items():KEYS[folder+'/'+col]=key

def views(db):
    for t,k in [('tracks','series,trial'),('predict','series,trial,ms,mode'),('policy','series,arm,step'),
                ('restart','site,phase,duration_ms'),('timing','series,clock,arm'),('sensor','series,arm,trial')]:
        db.execute(f'CREATE UNIQUE INDEX response_{t}_key ON response_{t}({k})')
    for tag,view in [('tracks','runs'),('predict','short'),('policy','observed'),('fixed','reference'),
                     ('timing','forecast'),('sensor','filter')]:
        db.execute(f"""CREATE VIEW response_{view} AS SELECT a.*,f.path FROM response_{tag} a
            JOIN files f ON f.path='视觉/执行器响应01/'||a.source AND f.sha256=a.digest""")
    db.executescript("""
    CREATE VIEW response_reconciled AS SELECT a.*,p.adapter,p.duplicate_index FROM response_restart a
        JOIN pivot_review p USING(site,phase,duration_ms,pending,cursor,stop_ms)
        WHERE p.trace=a.previous AND p.digest=a.source_digest;
    CREATE VIEW response_transfer AS SELECT a.series,a.trial,a.ms,a.mode,a.n,a.leg AS short_leg,a.wheel AS short_wheel,
        b.leg AS free_leg,b.wheel AS free_wheel,b.yaw,b.stop,a.path AS sample_file,b.path AS entire_file
        FROM response_short a JOIN response_runs b USING(series,trial);
    CREATE VIEW response_firmware AS SELECT a.series,a.step,a.arm,a.n,a.exact,b.n AS fixed_n,b.exact AS fixed_exact,
        t.joint,t.imu,t.hits AS prior_hits,t.frames AS prior_samples,a.path,b.path AS reference_file
        FROM response_observed a JOIN response_reference b USING(series,step,arm)
        JOIN response_clock t USING(series) WHERE t.chosen=1;
    """)
    counts=dict(runs=135,short=2160,transfer=2160,filter=60,firmware=60,forecast=30,observed=60,reference=60,
          start=594,pred_axes=10260,motor_axes=2565,packets=232,sens_axes=1140,time_axes=570,effort=400,
          decomposition=6669,bands=1053,frequency=648,parts=405,sensitivity=2106,normal=32,reconciled=192)
    for name,count in counts.items():
        require(db.execute(f'SELECT count(*) FROM response_{name}').fetchone()==(count,),name)
    for query,expected in [
        ("sum(n),sum(exact),sum(fixed_exact) FROM response_firmware WHERE arm='raw' and step='all'",(5951,5805,2571)),
        ("sum(n),sum(exact) FROM response_firmware WHERE arm='raw' and step='direct'",(79,76)),
        ("sum(n),sum(exact) FROM response_firmware WHERE arm!='raw' and step='direct'",(158,0)),
        ("sum(paired),sum(exact_age),sum(false_alarm),sum(missed) FROM response_cadence WHERE arm='period'",(79,79,0,0)),
        ("sum(states) FROM response_inputs",(59450,)),
        ("sum(review_frames),sum(id_matches),sum(permits),sum(new_receipts),sum(executions) FROM response_reconciled WHERE status='REVIEW' and device=0 and cursor=duplicate_cursor",(3072,3072,0,0,0)),
        ("count(*),sum(blocked) FROM response_refusal",(1536,1536)),
        ("sum(panels),sum(receipts) FROM response_normal",(96,1017)),
        ("count(*) FROM coasting_worlds",(352,))]:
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'response',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='response_'+KEYS[name]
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
              layers=len(used),runs=135,local_windows=594,observations=60,timing=30,restarts=192,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
