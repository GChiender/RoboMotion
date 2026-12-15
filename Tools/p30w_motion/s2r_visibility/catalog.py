"""Combined asset index for local queries over 200 layouts, motion and paired images."""
from contextlib import closing
import sqlite3,sys,tempfile,json
from pathlib import Path
from .store import ROOT,safe_copy,require,sha,check
from .rooms import FILES, O, footprint
from s2r_settle.catalog import table

PREVIOUS='87a72b79fb7671bb2f7239285057a031c831e2f5c0b0e857340d8c8694f13a15'
MANIFEST='ea28e1a4b87cc469aefa0a0a4e59c43c72aa0e80bb757010736ae882a6702764'
KEYS={'核验/任务':'runs','核验/回执':'acks','核验/逐图':'paired','核验/点检':'inspections','核验/过程':'ticks',
      '地图/布局':'maps','地图/分段':'plan','实图/原图逐帧':'images','实图/额外耗时':'cpu','原时序/整段门控':'gates',
      'brake/汇总':'brake','brake/各轴对照':'axes','brake/gyro_review/逐轴':'axes_events','brake/归因':'channels',
      'scene/原始双视':'pairs','scene/难例':'hard','scene/主操作逐帧':'main','scene/窗口汇总':'windows',
      'stamp/成对':'stamps','stamp/对照':'gyro_sync','stamp/全程':'epochs','stamp/原帧':'raw_timing'}

def views(db,o):
    db.execute('CREATE TABLE m_layouts(site TEXT PRIMARY KEY,label TEXT,family TEXT,width REAL,height REAL,boxes INTEGER,grid_cm TEXT UNIQUE,source TEXT)')
    old,new=[p.relative_to(O) for p in FILES]
    for src in (old,new,ROOT/'地图/地图.json'):
        path=o/src
        require(db.execute('SELECT sha256 FROM files WHERE path=?',(str(src),)).fetchone()==(sha(path),),'map source')
        maps=json.loads(path.read_text())
        if src==new:maps=maps['sites']
        for site,p in sorted(maps.items()):
            db.execute('INSERT INTO m_layouts VALUES (?,?,?,?,?,?,?,?)',
                (site,p['label'],p['family'],*p['size'],len(p['boxes']),footprint(p),str(src)))
    db.execute('CREATE UNIQUE INDEX motion_pair ON m_runs(site,arm)')
    db.execute('CREATE UNIQUE INDEX raw_identity ON m_images(session,seq,cam)')
    db.execute('CREATE UNIQUE INDEX paired_stamp ON m_stamps(session,seq)')
    db.execute('CREATE UNIQUE INDEX image_status ON m_pairs(session,seq)')
    db.execute('CREATE UNIQUE INDEX compute_time ON m_cpu(session,seq,cam)')
    db.execute("""CREATE VIEW visibility_runs AS
       SELECT r.*,l.label,l.family,f.path,f.bytes FROM m_runs r
       JOIN m_layouts l USING(site) JOIN m_maps s ON l.site=s.site AND s.grid_cm=l.grid_cm
       JOIN files f ON f.path='视觉/交付余量01/双组/'||r.source AND r.trace=f.sha256""")
    db.execute("""CREATE VIEW visibility_review AS SELECT * FROM visibility_runs WHERE clean=0""")
    db.execute("""CREATE VIEW recorded_frames AS SELECT i.*,t.ns AS cpu_ns,s.rear_minus_front_ns,s.slower_dequeue_ns,
       p.valid,p.issues,p.full AS full_bits,p.first AS first_bits,c.ready_ns,c.stamp_ns,c.received_ns,
       c.ready_ns-c.stamp_ns AS age_ns,c.strict,c.deadline_ns FROM m_images i
       JOIN m_cpu t USING(session,seq,cam) JOIN m_stamps s USING(session,seq)
       JOIN m_pairs p ON p.session=i.session AND p.seq=i.seq AND i.sha=
       CASE i.cam WHEN 'video0' THEN p.sha2560 WHEN 'video2' THEN p.sha2562 END
       AND i.board_ns=CASE i.cam WHEN 'video0' THEN p.t0 ELSE p.t2 END
       JOIN l_clock c ON i.session=c.session AND i.seq=c.seq AND c.profile='native'""")
    db.execute("""CREATE VIEW visibility_hard_frames AS SELECT f.*,h.period,h.ref,h.diff_person,h.diff_static
        FROM recorded_frames f JOIN m_hard h ON f.seq=h.seq AND f.cam=h.camera WHERE f.session='D'""")
    db.execute("""CREATE VIEW braking_review AS SELECT a."case" AS event,a.band,a.axis,a.unit,
       a.rmse AS prior,b.rmse AS candidate,b.rmse-a.rmse AS delta,a.passed AS old_pass,b.passed AS new_pass
       FROM m_axes_events a JOIN m_axes_events b USING("case",band,axis,unit)
       WHERE a.mode='history_t00' AND b.mode='per_axis_t20'""")
    for q, expected in [
        ('SELECT count(*),count(distinct grid_cm) FROM m_layouts',(200,200)),
        ('SELECT count(*),sum(strict),sum(clean),sum(signed) FROM visibility_runs',(64,60,26,184)),
        ('SELECT count(*) FROM visibility_review',(38,)),
        ('SELECT count(*),sum(permits),max(max_chain) FROM m_gates',(80,0,1)),
        ('SELECT count(*) FROM m_plan',(611,)),('SELECT count(*) FROM m_acks',(1181,)),
        ('SELECT count(*),sum(signed) FROM m_inspections',(188,184)),('SELECT count(*) FROM m_ticks',(32064,)),
        ('SELECT count(*),sum(edge) FROM recorded_frames',(23402,135)),
        ("SELECT count(*) FROM recorded_frames f JOIN alarm_frame a ON f.seq=a.sequence AND f.cam=a.camera AND f.sha=a.sha256 WHERE session='C'",(12800,)),
        ('SELECT count(*) FROM visibility_hard_frames',(81,)),
        ('SELECT count(*) FROM visibility_hard_frames WHERE edge=1 AND seq=4631',(1,)),
        ('SELECT count(*) FROM braking_review',(304,)),
        ("SELECT count(*),sum(new_pass) FROM braking_review WHERE band='all'",(76,53)),
        ('SELECT sum(present),sum(rejected) FROM m_epochs',(137292,21421)),
        ("""SELECT count(*) FROM m_runs r JOIN (SELECT site,arm,sum(occupied*permit)*20 ms FROM m_ticks
           GROUP BY 1,2) b USING(site,arm) WHERE r.overlap_ms=b.ms""",(64,))]:
        got=db.execute(q).fetchone()
        require(got==expected,str((q,got,expected)))

def index(o, previous, out):
    root = o / ROOT
    require(sha(previous)==PREVIOUS and sha(root/'SHA256SUMS')==MANIFEST, 'source')
    files = check(root)
    files[root/'SHA256SUMS'] = MANIFEST
    require(len(files)==1446, 'tree')
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        part = Path(work)/'index.sqlite3'
        safe_copy(previous,part)
        with closing(sqlite3.connect(part)) as db, db:
            n = 0
            for f,digest in sorted(files.items()):
                name = f.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (name,'visibility',f.stat().st_size,digest))
                if f.suffix != '.csv':
                    continue
                key = f.relative_to(root).with_suffix('').as_posix()
                tbl = 'm_'+KEYS.get(key,'source_%03d'%n)
                count, names = table(db,f,tbl)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',
                           (name,tbl,count,digest))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',
                               [(tbl,k,v) for k,v in names.items()])
                n += 1
            require(n==67,'missing CSV')
            views(db,o)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)], 'db')
            counts = dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                          csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                          tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                          views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                          new_sources=n, joined_frames=23402, linked_runs=64, layouts=200)
        safe_copy(part,out)
    print(counts, sha(out))
    return counts


if __name__=='__main__':
    index(*map(Path,sys.argv[1:]))
