"""Keep raw evidence linked to each trial and to the previous 352-map offline scheduler."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
SQLITE='b6229527596bc3f3f4d8462247d6901460ffb0c26812e810361537c9ed5efc13'
ROOT=Path('视觉/起始状态01')
KEYS={}
for folder,names in {
    '复算':{'窗口':'windows','轨迹':'tracks','停车':'stops','逐轴':'axes','配时':'clocks','分组':'groups'},
    '衔接':{'衔接':'chain','连续窗口':'long_windows','连续轴':'long_axes','连续停车':'long_stops'},
    '分解':{'航向':'heading','航向分解':'components'},
    'past/正式':{'前史':'history','前拍':'initial','十六轴':'seed','条件误差':'conditional','轮端前馈':'stand','计数':'counts'},
    'edge/正式':{'逐轴':'delay','配对':'paired','起点':'starts','干预':'frozen','时延':'lag'},
    'vision/正式':{'原帧':'images','帧间':'pairs','参考':'refs','时点':'markers','窗口':'optic','停后':'quiet'}
}.items():
    for col,key in names.items():KEYS[folder+'/'+col]=key

def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX prefix_trials ON prefix_tracks(series,branch);
    CREATE UNIQUE INDEX prefix_windows_key ON prefix_windows(series,branch,window);
    CREATE UNIQUE INDEX prefix_pairs_key ON prefix_paired(turn,joint);
    CREATE UNIQUE INDEX prefix_angles ON prefix_heading(branch,event,phase);
    CREATE VIEW prefix_runs AS SELECT a.*,f.path,p.source_sha256 FROM prefix_tracks a
        JOIN files f ON f.path='视觉/起始状态01/'||a.source AND f.sha256=a.digest
        JOIN prefix_initial p ON p.series=a.series AND p.start_ns=a.tick_ns;
    CREATE VIEW prefix_segments AS SELECT a.*,f.path FROM prefix_chain a
        JOIN files f ON f.path='视觉/起始状态01/'||a.source AND f.sha256=a.digest;
    CREATE VIEW prefix_delta AS SELECT a.series,a.branch,a.window,a.samples,
       a.leg-b.leg AS diff_leg,a.wheel-b.wheel AS diff_wheel,a.gyro-b.gyro AS diff_gyro,
       a.yaw-b.yaw AS diff_yaw,a.tilt-b.tilt AS diff_tilt,k.path
       FROM prefix_windows a JOIN prefix_windows b USING(series,window)
       JOIN prefix_runs k ON k.series=a.series AND k.branch=a.branch WHERE b.branch='sr9';
    CREATE VIEW prefix_verified_edges AS SELECT p.turn,p.joint,p.delta_ms,p.lo_ms,p.hi_ms,
       CASE p.interval_4ms WHEN 'True' THEN 1 WHEN 'False' THEN 0 END AS interval_4ms,
       p.independent,e.actual_ms,e.replay_ms FROM prefix_paired p
       JOIN prefix_starts e USING(turn,joint) WHERE p.reason='paired' AND e.arm='sr9'
       AND e.age=100 AND e.reason='paired' AND e.delta_ms=p.delta_ms;
    CREATE VIEW prefix_camera_turns AS SELECT p.*,q.phase,q.error,q.meas,q.est,q.branch
       FROM prefix_quiet p JOIN prefix_heading q USING(event) WHERE q.phase='stop';
    """)
    for name,count in dict(runs=66,segments=11,delta=330,windows=330,axes=6270,clocks=11916,
          long_axes=2090,lag=384,delay=16,heading=187,initial=6,seed=96,verified_edges=9,
          camera_turns=88,pairs=1324,images=566,starts=768,stand=3619,paired=128).items():
        require(db.execute(f'SELECT count(*) FROM prefix_{name}').fetchone()==(count,),name)
    for sql,expected in [("SELECT sum(used),sum(shift!=0) FROM prefix_clocks",(11124,762)),
        ("SELECT sum(interval_4ms),sum(independent),count(interval_4ms),sum(interval_4ms!=(lo_ms>=-4 AND hi_ms<=4)) FROM prefix_verified_edges",(3,0,9,0)),
        ("SELECT sum(passed) FROM prefix_windows WHERE window='total'",(0,)),
        ("SELECT count(*) FROM prefix_heading h JOIN prefix_segments s USING(branch) WHERE h.phase='stop'",(44,)),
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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'prefix',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='prefix_'+KEYS[name]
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
              layers=len(used),runs=66,continuous=11,paired=9,layouts=352)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
