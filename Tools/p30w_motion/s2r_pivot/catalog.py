"""Append telemetry, controls and mission evidence to a verified copy of the previous index."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='da826ac8868b6e579ebc78073689810fde2c0ce1d85bffecca6ab89038b8b8fd'
ROOT=Path('视觉/转向切换01')
KEYS={}
for folder,names in {
    '评分':{'窗口':'windows','逐轴':'axes','冲量':'impulse'},
    '分轴':{'组合':'combinations','贡献':'effects'},
    '接触':{'选择':'training'},
    '筛查':{'排序':'ranking','整段':'tracks','停车':'stop','变化':'delta'},
    'grip/正式':{'窗口':'grip','接触':'contact','轮组':'footprints','序列':'sequence'},
    'sight/正式':{'影像':'images','配准':'pairs','纯视觉':'estimates','对照':'comparisons','汇总':'vision'},
    'rate/正式':{'轨迹':'gains','分窗':'segments','逐轴':'joints','汇总':'speed'},
    '重连':{'核验':'outage'},'对账':{'待核':'pending'}
}.items():
    for col,key in names.items():KEYS[folder+'/'+col]=key

def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX pivot_trials ON pivot_tracks(series,trial);
    CREATE UNIQUE INDEX pivot_keys ON pivot_windows(event,branch,kind,lead);
    CREATE UNIQUE INDEX pivot_masks ON pivot_combinations(event,lead,mask);
    CREATE UNIQUE INDEX pivot_jobs ON pivot_outage(site,phase,duration_ms);
    CREATE UNIQUE INDEX pivot_actions ON pivot_pending(site,phase,duration_ms);
    CREATE VIEW pivot_runs AS SELECT a.*,f.path,d.selected,d.regressions FROM pivot_tracks a
        JOIN files f ON f.path='视觉/转向切换01/'||a.source AND f.sha256=a.digest
        JOIN pivot_delta d USING(series,trial);
    CREATE VIEW pivot_swaps AS SELECT a.*,f.path FROM pivot_windows a
        JOIN files f ON f.path='视觉/转向切换01/'||a.source AND f.sha256=a.digest;
    CREATE VIEW pivot_rates AS SELECT a.*,f.path FROM pivot_gains a
        JOIN files f ON f.path='视觉/转向切换01/rate/正式/'||a.source AND f.sha256=a.digest;
    CREATE VIEW pivot_review AS SELECT a.*,b.pending,b.cursor,b.adapter,b.target,b.permit,b.executed,f.path
        FROM pivot_outage a JOIN pivot_pending b USING(site,phase,duration_ms,stop_ms,status)
        JOIN files f ON f.path='视觉/转向切换01/'||a.source AND f.sha256=a.digest;
    CREATE VIEW pivot_events AS SELECT a.*,b.axis,b.rmse,b.bias,b.torque_rms,c.slip AS wheel_slip
        FROM pivot_swaps a JOIN pivot_axes b USING(event,branch,kind,lead)
        LEFT JOIN pivot_impulse c USING(event,branch,kind,lead,axis);
    """)
    for name,count in dict(runs=135,swaps=160,rates=14,review=192,events=2560,impulse=640,
            combinations=512,effects=240,stop=216,training=27,ranking=27,grip=120,contact=80,
            footprints=600,sequence=14440,images=56,pairs=648,estimates=144,comparisons=144,
            vision=16,segments=140,joints=2926,speed=14).items():
        require(db.execute(f'SELECT count(*) FROM pivot_{name}').fetchone()==(count,),name)
    for sql,expected in [
        ("SELECT count(*),sum(passed),sum(regressions) FROM pivot_runs WHERE selected=1 AND trial=15",(5,0,23)),
        ("SELECT count(distinct site),sum(granted),sum(permit),sum(executed),sum(id_consistent),sum(before_rest),sum(offline_restart) FROM pivot_review WHERE status='REVIEW' AND device=0 AND authorized=0 AND adapter='missing'",(32,0,0,0,0,96,96)),
        ("SELECT count(*) FROM coasting_worlds",(352,))]:
        actual=db.execute(sql).fetchone()
        require(actual==expected,sql+str(actual))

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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'pivot',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='pivot_'+KEYS[name]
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
              layers=len(used),runs=160,combinations=512,contacts=135,outages=192,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
