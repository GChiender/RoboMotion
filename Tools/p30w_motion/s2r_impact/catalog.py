"""Content-linked fifth simulation index. Build only from the sealed data and prior index."""
from contextlib import closing
from pathlib import Path
import sys,sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,require,sha,check,table
from s2r_reserve.restore import SQLITE
from .archive_local import ROOT
from . import view

MANIFEST='b1ef7ea7644b82f7f1f1bb8b33ecb8f4df6c446d448d0ca60ed9c1e4205c73f8'
PAGE='0a561f433f96286a351c81f94518db6c18c547a4679eb2f945e26521c085dc4c'
KEYS={'核验/任务':'jobs','核验/时序':'ticks','核验/回执':'steps','核验/点检':'checks','核验/分组':'groups',
      '预警/分支':'branches','预警/余量':'advance','axle/力矩边沿':'edges','axle/汇总':'motions',
      'axle/逐轴':'physical','axle/轮缘分解':'rim','stream/交接':'handover','stream/门控':'gates',
      'stream/逐对':'service','stream/汇总':'images','stream/边沿':'signals'}
def views(db):
    db.execute('CREATE UNIQUE INDEX impact_task ON impact_jobs(site,kind,physics,arm)')
    db.execute('CREATE UNIQUE INDEX impact_tick ON impact_ticks(site,kind,version,arm,t)')
    db.execute('CREATE UNIQUE INDEX impact_file ON impact_handover(session,seq)')
    db.execute("""CREATE VIEW impact_runs AS SELECT t.*,s.label,s.family,f.path,f.bytes
       FROM impact_jobs t JOIN n_sites s USING(site) JOIN files f
       ON f.sha256=t.trace AND f.path='视觉/突现制动01/'||t.source""")
    db.execute("""CREATE VIEW impact_preview AS SELECT b.*,f.path FROM impact_branches b
      JOIN files f ON f.sha256=b.sha AND f.path='视觉/突现制动01/预警/'||b.file
      JOIN impact_jobs j ON b.site=j.site AND b.arm=j.arm AND j.kind='near' AND j.trace=b.source""")
    db.execute("""CREATE VIEW impact_events AS SELECT a.*,b.overlap_ms,b.first_ms,b.first_conflict_ms FROM impact_advance a
      JOIN (SELECT t.*,r.overlap_ms FROM impact_preview t JOIN impact_runs r ON t.site=r.site AND t.arm=r.arm
         AND t.source=r.trace AND r.kind='near' WHERE t.reference=1) b USING(site,arm)""")
    db.execute("""CREATE VIEW impact_timing AS SELECT a.* FROM impact_handover a
      JOIN n_frames x ON a.session=x.session AND a.seq=x.seq AND x.cam='video0' AND x.sha=a.video0_sha256
      JOIN n_frames y ON a.session=y.session AND a.seq=y.seq AND y.cam='video2' AND y.sha=a.video2_sha256""")
    db.execute("""CREATE VIEW impact_axis_delta AS SELECT a."case" AS event,a.axis,a.unit,a.rmse AS m57,b.rmse AS a54,
       b.rmse-a.rmse AS delta,a.passed AS before,b.passed AS after FROM impact_physical a
       JOIN impact_physical b USING("case",axis,band,unit)
       WHERE a.mode='m57' AND b.mode='a54' AND a.band='all' AND a."case" IN ('D2L','D2R','CL3','CR2')""")
    for q,expected in [
      ('SELECT count(*),sum(strict),sum(clean),sum(signed),count(distinct trace) FROM impact_runs',(256,256,137,768,185)),
      ('SELECT sum(overlap_ms>0),sum(gap_mm<=0),sum(empty_stop),sum(episodes),sum(missed) FROM impact_runs',(103,18,16,384,0)),
      ('SELECT count(*) FROM impact_steps',(4864,)),('SELECT count(*),sum(signed) FROM impact_checks',(768,768)),
      ('SELECT count(*) FROM impact_groups',(32,)),('SELECT count(*) FROM impact_ticks',(66560,)),
      ("""SELECT count(*) FROM impact_jobs a JOIN (SELECT site,kind,version,arm,sum(overlap_ms) ms,count(*) n
           FROM impact_ticks GROUP BY 1,2,3,4) b USING(site,kind,version,arm) WHERE b.n=260 and a.overlap_ms=b.ms""",(256,)),
      ('SELECT count(*) FROM impact_preview',(160,)),('SELECT count(*) FROM impact_events',(16,)),
      ('SELECT count(*) FROM impact_axis_delta',(76,)),
      ("""SELECT count(*),sum(status='within') FROM impact_edges WHERE scale=1 AND "case" IN ('D2L','D2R','CL3','CR2')""",(64,46)),
      ('SELECT count(*),sum(permits),max(max_chain) FROM impact_gates',(120,0,1)),
      ('SELECT count(*) FROM impact_service',(3456,)),('SELECT count(*),sum(gap) FROM impact_timing',(11699,17)),
      ("SELECT count(*),sum(gap) FROM impact_timing WHERE session='D' and seq between 4474 and 5048",(575,12))]:
        got=db.execute(q).fetchone()
        require(got==expected,str((q,got,expected)))

def build(o,old,out):
    src=o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==MANIFEST,'source')
    files=check(src)
    files[src/'SHA256SUMS']=MANIFEST
    require(len(files)==6099,'inventory')
    with tempfile.TemporaryDirectory(dir=out) as d:
        part=Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db,db:
            n=0
            for f,digest in sorted(files.items()):
                rel=f.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',(rel,'impact',f.stat().st_size,digest))
                if f.suffix!='.csv':continue
                key=f.relative_to(src).with_suffix('').as_posix()
                tag='impact_'+KEYS.get(key,'data_%03d'%n)
                count,columns=table(db,f,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,digest))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',[(tag,k,v) for k,v in columns.items()])
                n+=1
            require(n==31,'csv')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)],'integrity')
            info=dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                new_sources=n,linked_handoffs=11699,linked_runs=256,layouts=224)
        html=Path(d)/'横穿与制动.html'
        with html.open('x') as fp:fp.write(view.render(src))
        require(sha(html)==PAGE,'page')
        info.update(sqlite_sha256=sha(part),html_sha256=PAGE)
        for file in (part,html):safe_copy(file,out/file.name)
    return info
if __name__=='__main__':print(build(*map(Path,sys.argv[1:])))
