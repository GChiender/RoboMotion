"""Recreate the linked SQLite database, without using source DB writes or credential stores."""
from contextlib import closing
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import check,sha,safe_copy,require,table
from s2r_impact.archive_check import SQLITE
ROOT=Path('视觉/盲口观察01')
KEYS={'复核':'latch','核验/任务':'jobs','核验/时序':'ticks','核验/配对':'pairs','核验/回执':'steps','核验/点检':'stations',
      '核验/分组':'groups','实录/实录':'rgb','实录/加遮挡':'overlays','clock/整场':'gates','clock/分层':'layers',
      'clock/源时刻':'frames','clock/容限':'limits','clock/筛选':'candidate','clock/窗口钟差':'skew',
      'rear/分轴归因':'attribution','rear/窗口':'branches','rear/板时':'board_samples','rear/几何/静态':'static',
      'rear/几何/轮高逐轴':'axes','rear/几何/等效轮高':'radius','cold/巡检库':'sqlite_files','cold/逐帧':'images',
      'cold/批次':'batches','cold/数据表':'postgres','cold/遥测':'topics','cold/目录核对':'files'}

def views(db):
    db.executescript("""
    CREATE UNIQUE INDEX blind_by_key ON blind_jobs(site,kind,arm,home_x);
    CREATE UNIQUE INDEX blind_by_tick ON blind_ticks(site,kind,arm,home_x,t);
    CREATE UNIQUE INDEX blind_frames_uid ON blind_frames(session,seq);
    CREATE VIEW blind_runs AS SELECT j.*,s.label,s.family,f.path FROM blind_jobs j
      JOIN n_sites s USING(site) JOIN files f ON f.path='视觉/盲口观察01/'||j.source AND f.sha256=j.trace;
    CREATE VIEW blind_bay AS SELECT a.site,a.kind,a.arm,a.gap_mm AS entry_mm,b.gap_mm AS bay_mm,
      a.overlap_ms AS entry_overlap,b.overlap_ms AS bay_overlap,a.before_entry AS entry_ok,b.before_entry AS bay_ok,
      a.strict AS entry_complete,b.strict AS bay_complete,a.end_ms AS entry_end,b.end_ms AS bay_end,
      a.trace AS entry_sha,b.trace AS bay_sha FROM blind_runs a JOIN blind_runs b USING(site,kind,arm)
      WHERE a.home_x=1.2 AND b.home_x=1.0;
    CREATE VIEW blind_real AS SELECT t.*,f.stamp_ns,f.rx_ns,f.imu_age_max_ns FROM blind_rgb t
      JOIN blind_frames f USING(session,seq) JOIN n_frames p ON p.session=t.session AND p.seq=t.seq AND p.cam=t.cam AND p.sha=t.sha;
    CREATE VIEW blind_axis_delta AS SELECT a."case" AS event,a.axis,a.rmse AS baseline,b.rmse AS shifted,
      b.rmse-a.rmse AS change,CASE WHEN a.axis LIKE '%foot_joint' THEN .15
      WHEN a.axis LIKE 'w_' THEN .05 ELSE .02 END AS screening FROM blind_axes a JOIN blind_axes b
      USING("case",axis,mode,given) WHERE a."group"='review' AND a.given=0 AND a.mode='a54' AND a.sign=0 AND b.sign=1;
    """)
    for sql,exp in [
        ('SELECT count(*),count(distinct site) FROM blind_runs',(288,8)),
        ('SELECT count(*) FROM blind_bay',(112,)),
        ('SELECT count(*),sum(added),sum(usable*added) FROM blind_real',(10602,228,0)),
        ('SELECT count(*) FROM blind_axis_delta',(76,)),
        ("SELECT sum(baseline<=screening),sum(shifted<=screening) FROM blind_axis_delta WHERE axis LIKE '%foot_joint'",(8,10)),
        ('SELECT count(*),sum(permits_early),sum(permits_full) FROM blind_gates',(40,0,0)),
        ('SELECT count(*),sum(restored_files) FROM blind_batches',(32,589001)),
        ('SELECT sum(frames),sum(flagged),max(max_abs_match_ns) FROM blind_images',(10602,14,2502575)),
        ('SELECT sum(logical_equal),sum(byte_equal),sum(refs) FROM blind_sqlite_files',(31,0,1196)),
        ("SELECT count(*),sum(worst_ns>=0) FROM blind_limits WHERE source='rx'",(1508,91)),
        ('SELECT count(*) FROM blind_pairs',(144,)),
        ('SELECT count(*),sum(permit+request+cmd),min(short_ms),max(short_ms) FROM blind_latch',(15,0,100,400)),
        ('SELECT count(*),sum(plain_equal) FROM blind_postgres',(4,4)),
        ('SELECT count(*) FROM blind_groups',(36,)),
        ("""SELECT count(*) FROM blind_runs a JOIN
            (SELECT site,arm,kind,home_x,sum(overlap_ms) ms,count(*) n FROM blind_ticks GROUP BY 1,2,3,4) b
            USING(site,arm,kind,home_x) WHERE b.ms=a.overlap_ms AND 20*b.n=a.horizon_ms""",(288,)),
        ("""SELECT count(*) FROM blind_runs WHERE strict=1 AND (steps!=tasks OR signed!=3 OR stable_end!=1)""",(0,))]:
        v=db.execute(sql).fetchone()
        require(v==exp,str([sql,v,exp]))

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
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'blind',file.stat().st_size,key))
                if file.suffix!='.csv':continue
                name=file.relative_to(src).with_suffix('').as_posix()
                tag='blind_'+KEYS[name]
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
              layers=len(used),runs=288,layouts=224)
        safe_copy(part,out/part.name)
        result['sqlite_sha256']=sha(part)
    return result
