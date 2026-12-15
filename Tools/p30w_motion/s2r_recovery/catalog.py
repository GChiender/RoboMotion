"""Extend the verified 168-layout catalog. Every crossing links to its source by path and digest."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
from .store import ROOT, GROUPS, safe_copy, check, sha, require
from s2r_settle.catalog import table

PREVIOUS = 'dac0b3e6f18eb2feaca2e3f89b25b817ad1c672bf74c61feeabbdcccf57166b4'
MANIFEST = 'b673eef0dd88778104a228ac6d867d0b9589fbdc6cd2d26cf1638c5f0c0d4ad6'
NAMES = ('development', 'held', 'phased', 'recovery')
KEYS = {'alarm/复核时标':'alarm', 'budget/交付时间':'clock', 'budget/时效汇总':'budget',
        'timing/汇总':'timing', 'timing/预测/逐轴':'axes', 'stop/复核/分支':'stop',
        'budget/告警边沿':'edges', 'timing/核验':'braking', 'alarm/双路':'pairs'}
for cn, name in zip(GROUPS, NAMES, strict=True):
    for label, suffix in [('任务',''),('回执','_acks'),('横穿','_ticks'),('点检','_photos')]:
        KEYS[cn+'核对/'+label] = name+suffix


def views(db):
    columns = [row[1] for row in db.execute('pragma table_info(l_development)')]
    fields = ','.join('"'+name+'"' for name in columns)
    combined = ' UNION ALL '.join('SELECT '+fields+' FROM l_'+s for s in NAMES)
    db.execute("""CREATE VIEW crossing_runs AS SELECT r.*,f.bytes,f.path FROM ("""+combined+
        """) r JOIN files f ON f.path='视觉/横穿复核01/'||r.source AND f.sha256=r.trace""")
    for suf in ('acks','ticks','photos'):
        db.execute('CREATE VIEW crossing_'+suf+' AS '+
                   ' UNION ALL '.join('SELECT * FROM l_'+s+'_'+suf for s in NAMES))
    db.execute('CREATE VIEW crossing_review AS SELECT * FROM crossing_runs WHERE no_occupied_permit=0')
    db.execute('CREATE UNIQUE INDEX l_alarms ON l_alarm(seq,camera)')
    db.execute('CREATE UNIQUE INDEX l_session ON l_clock(session,profile,seq)')
    db.execute("""CREATE VIEW alarm_frame AS
       SELECT c.*,a.risk,a.first,a.full,a.review_bits,a.first_ns,a.full_ns,b.first_positive_ns,
              b.received_ns,b.dequeue_max_ns,b.advance_ns
       FROM l_alarm a JOIN timing_camera c
         ON a.seq=c.sequence AND a.camera=c.camera AND a.sha256=c.sha256
            AND a.host_ns=c.host_ns AND a.board_ns=c.board_ns
       JOIN l_clock b ON b.seq=c.sequence AND b.profile='native' AND b.session='C'
            AND b.ready_ns=c.ready_ns AND b.received_ns=c.pair_received_ns""")
    for sql, expected in [
        ('SELECT count(*),count(distinct site),sum(strict),sum(no_occupied_permit) FROM crossing_runs',(144,44,118,74)),
        ('SELECT count(*) FROM crossing_review',(70,)),
        ('SELECT count(*) FROM crossing_acks',(2336,)),('SELECT count(*) FROM crossing_ticks',(57479,)),
        ('SELECT count(*) FROM crossing_photos',(354,)),
        ('SELECT count(*),sum(pair_three) FROM alarm_frame',(12800,12764)),
        ('SELECT count(distinct site) FROM arrival_runs',(168,)),
        ('SELECT count(*) FROM l_clock WHERE profile="native"',(11701,)),
        ('SELECT count(*),sum(strict),sum(no_occupied_permit),sum(occupied_permits) FROM l_recovery',(12,12,8,8)),
        ('SELECT count(*) FROM crossing_runs WHERE site NOT IN (SELECT site FROM arrival_runs)',(0,)),
        ('''SELECT count(*) FROM crossing_runs r JOIN
          (SELECT "group",site,mode,sum(occupied*permit) AS n FROM crossing_ticks GROUP BY 1,2,3) s
          USING("group",site,mode) WHERE r.occupied_permits=s.n''',(144,))]:
        got = db.execute(sql).fetchone()
        require(got == expected, str((sql, got, expected)))


def index(o, previous, out):
    root = o / ROOT
    require(sha(previous)==PREVIOUS and sha(root/'SHA256SUMS')==MANIFEST, 'source')
    files = check(root)
    files[root/'SHA256SUMS'] = MANIFEST
    require(len(files)==2639, 'tree')
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        part = Path(work)/'index.sqlite3'
        safe_copy(previous,part)
        with closing(sqlite3.connect(part)) as db, db:
            n = 0
            for f,digest in sorted(files.items()):
                name = f.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (name,'recovery',f.stat().st_size,digest))
                if f.suffix != '.csv':
                    continue
                key = f.relative_to(root).with_suffix('').as_posix()
                tbl = 'l_'+KEYS.get(key,'source_%03d'%n)
                count, names = table(db,f,tbl)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',
                           (name,tbl,count,digest))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',
                               [(tbl,k,v) for k,v in names.items()])
                n += 1
            require(n==48,'missing CSV')
            views(db)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)], 'db')
            counts = dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                          csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                          tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                          views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                          new_sources=n, joined_frames=12800, linked_runs=144)
        safe_copy(part,out)
    print(counts, sha(out))
    return counts


if __name__=='__main__':
    index(*map(Path,sys.argv[1:]))
