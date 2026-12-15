"""Extend the verified previous catalog with the new trials and measured clock evidence."""
from contextlib import closing
import sqlite3,sys,tempfile,json
from pathlib import Path
from .store import ROOT,safe_copy,require,sha,check
from s2r_settle.catalog import table
from s2r_recovery.layouts import footprint

PREVIOUS='a6839e4b2b79a232e5eb343dc3f0975905ea407dc0592625a11bafe497a75c7b'
MANIFEST='b06949ffe9b0e7d9e259dc069bc76098973080b26c41294b6074a96fd992dbd6'
KEYS={'环境目录':'sites','训练组/训练':'training','核验/任务':'jobs','核验/轮控':'actions','核验/点检':'checks',
    '核验/过程':'stream','核验/回执':'receipts','压力/任务':'stress','压力/点检':'pressure','压力/过程':'timing',
    '地图/布局':'map','地图/分段':'plan','rr/逐轴':'physical','rr/各次':'events','rr/轮地':'loads',
    'cam/姿态增量':'camera','cam/三轴对照':'motion','实图/原图逐帧':'frames','实图/额外耗时':'extra',
    '排队/时限':'clock','排队/回放':'leases','fast/逐对':'speed','fast/优先/逐对':'priority'}

def views(db,o):
    src=o/ROOT/'地图/地图.json'
    maps=json.loads(src.read_text())
    for key,m in maps.items():
        row=db.execute('SELECT grid_cm FROM n_sites WHERE site=?',(key,)).fetchone()
        require(row==(footprint(m),),'layout mismatch')
    db.execute('CREATE UNIQUE INDEX n_sites_id ON n_sites(site)')
    db.execute('CREATE UNIQUE INDEX n_sites_grid ON n_sites(grid_cm)')
    db.execute('CREATE UNIQUE INDEX n_frames_id ON n_frames(session,seq,cam)')
    db.execute('CREATE UNIQUE INDEX n_act_id ON n_actions(site,arm,t,wheel)')
    db.execute('CREATE UNIQUE INDEX n_tick ON n_stream(site,arm,t)')
    for source,tag,folder in [('jobs','reserve_runs','三组'),('stress','reserve_stress','轮地')]:
        db.execute(f'CREATE UNIQUE INDEX n_{source}_id ON n_{source}(site,arm)')
        db.execute(f"""CREATE VIEW {tag} AS SELECT t.*, s.label, s.family, f.path,f.bytes FROM n_{source} t
           JOIN n_sites s USING(site) JOIN n_map m ON m.site=s.site AND m.grid_cm=s.grid_cm
           JOIN files f ON f.path='视觉/横穿余量01/{folder}/'||t.source AND t.trace=f.sha256""")
    db.execute("""CREATE VIEW reserve_review AS SELECT a.site,a.label,a.kind,a.arm,a.brake_mm,b.brake_mm AS m57_mm,
         a.stable_from_deny_ms,b.stable_from_deny_ms AS m57_stop_ms,a.overlap_ms,b.overlap_ms AS m57_overlap_ms
         FROM reserve_runs a JOIN reserve_stress b USING(site,arm)""")
    db.execute("""CREATE VIEW reserve_axes AS SELECT a."case" AS event,a.band,a.axis,a.unit,a.rmse AS prior,b.rmse AS m57,
        b.rmse-a.rmse AS delta,a.passed AS old_pass,b.passed AS new_pass FROM n_physical a
        JOIN n_physical b USING("case",band,axis,unit) WHERE a.mode='base' AND b.mode='m57'
        AND a."case" IN ('D2L','D2R','CL3','CR2')""")
    db.execute("""CREATE VIEW reserve_images AS SELECT f.*,q.ns AS extra_ns,r.age_ns,r.strict,r.rear_minus_front_ns
        FROM n_frames f JOIN n_extra q USING(session,seq,cam) JOIN recorded_frames r
        USING(session,seq,cam,board_ns,sha)""")
    db.execute("""CREATE VIEW reserve_delivery AS SELECT a.family,a.arm,a.mode,a.phase_ms,a.permits,a.max_chain,
        a.first,b.budget_ms,b.overdue,b.worst_gap_ms FROM n_leases a JOIN n_clock b USING(family,arm,mode)""")
    for q,expected in [
        ('SELECT count(*),count(distinct family) FROM n_sites',(224,99)),
        ('SELECT count(*) FROM m_layouts JOIN n_sites USING(site,grid_cm)',(200,)),
        ('SELECT count(*),count(distinct site) FROM n_training',(80,16)),
        ('SELECT count(*),sum(strict),sum(clean),sum(signed) FROM reserve_runs',(72,72,28,216)),
        ('SELECT count(*),sum(strict),sum(clean),sum(signed) FROM reserve_stress',(16,16,0,48)),
        ('SELECT count(*) FROM reserve_review',(16,)),('SELECT count(*) FROM n_plan',(452,)),
        ('SELECT count(*),sum(signed) FROM n_checks',(216,216)),
        ('SELECT count(*) FROM n_receipts',(1356,)),
        ('SELECT count(*) FROM n_actions JOIN n_stream USING(site,arm,t) WHERE permit=0',(2276,)),
        ('SELECT count(*) FROM reserve_axes',(304,)),
        ("SELECT count(*),sum(new_pass) FROM reserve_axes WHERE band='all'",(76,57)),
        ('SELECT count(*) FROM reserve_images',(23402,)),
        ('SELECT count(*),sum(permits),max(max_chain) FROM reserve_delivery',(320,0,1)),
        ('SELECT count(*) FROM n_speed WHERE warm=0',(2304,)),('SELECT count(*) FROM n_priority WHERE warm=0',(2304,)),
        ("""SELECT count(*) FROM n_jobs r JOIN (SELECT site,arm,sum(occupied*permit)*20 ms FROM n_stream
           GROUP BY 1,2) b USING(site,arm) WHERE r.overlap_ms=b.ms""",(72,))]:
        got=db.execute(q).fetchone()
        require(got==expected,str((q,got,expected)))

def index(o, previous, out):
    root = o / ROOT
    require(sha(previous)==PREVIOUS and sha(root/'SHA256SUMS')==MANIFEST, 'source')
    files = check(root)
    files[root/'SHA256SUMS'] = MANIFEST
    require(len(files)==2118, 'tree')
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        part = Path(work)/'index.sqlite3'
        safe_copy(previous,part)
        with closing(sqlite3.connect(part)) as db, db:
            n = 0
            for f,digest in sorted(files.items()):
                name = f.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (name,'reserve',f.stat().st_size,digest))
                if f.suffix != '.csv':
                    continue
                key = f.relative_to(root).with_suffix('').as_posix()
                tbl = 'n_'+KEYS.get(key,'source_%03d'%n)
                count, names = table(db,f,tbl)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',
                           (name,tbl,count,digest))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',
                               [(tbl,k,v) for k,v in names.items()])
                n += 1
            require(n==52,'missing CSV')
            views(db,o)
            require(db.execute('pragma integrity_check').fetchall()==[('ok',)], 'db')
            counts = dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                          csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                          tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                          views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                          new_sources=n, joined_frames=23402, linked_runs=88, layouts=224)
        safe_copy(part,out)
    print(counts, sha(out))
    return counts


if __name__=='__main__':
    index(*map(Path,sys.argv[1:]))
