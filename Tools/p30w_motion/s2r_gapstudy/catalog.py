"""Frozen simulation run index and links to previous time assumptions."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .worlds import DB as SQLITE
ROOT=Path('视觉/板端时差01')
SCOPES=('isolate','motion','real','clock')
KEYS={'建模/场景':'layouts','核验/复核':'raw','核验/前进':'forward','核验/相位':'phase','调度/停稳':'still',
      'isolate/正式/替换':'legs','motion/正式/逐轴':'axes','clock/正式/预报':'alarm','real/正式/逐窗':'vision','clock/正式/原包邻域':'packets'}
def tag_for(name):
    return 'gap_'+KEYS.get(name,'file_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    prefix=str(ROOT)
    db.executescript(f"""
    CREATE UNIQUE INDEX gap_hash ON gap_layouts(shape);
    CREATE UNIQUE INDEX gap_grid ON gap_layouts(grid_cm);
    CREATE UNIQUE INDEX gap_site ON gap_layouts(site);
    CREATE UNIQUE INDEX gap_profile ON gap_raw(site,profile);
    CREATE UNIQUE INDEX gap_site_profile ON gap_forward(site,profile);
    CREATE VIEW gap_stop AS
      SELECT m.label,m.family,r.*,x.path AS full_path FROM gap_raw r JOIN gap_layouts m USING(site,shape)
         JOIN files x ON x.path='{prefix}/试验/'||r.profile||'/4/ok/'||r.site||'/'||r.source AND x.sha256=r.trace
      UNION ALL
      SELECT m.label,m.family,r.site,r.profile,r.mode,r.reason,r.span,r.channel,r.ordinal,r.phase_ns,r.first,r.last,r.before,r.board,
        r.board_gap,r.host_gap,r.poll,r.notice_ns,r.reaction_ms,r.fault_ms,r.first_permit,r.active,r.vxy,r.omega,r.zero_ms,r.quiet_ms,
        r.travel_mm,r.yaw_deg,r.first_cmd,r.first_mit,r.first_plant,r.checked,r.pairs,r.restarts,r.unknown,r.source,r.trace,
        r.baseline,r.route,r.rgb,r.monitor,r.camera,r.shape,x.path AS full_path
      FROM gap_forward r JOIN gap_layouts m USING(site,shape) JOIN files x
         ON x.path='{prefix}/前进/试验/pauseC/4/ok/'||r.site||'/'||r.source AND x.sha256=r.trace;
    CREATE VIEW gap_recurrence AS SELECT t.site,t.label,t.mode,t.zero_ms,t.quiet_ms,t.travel_mm,t.yaw_deg,
        s.quiet_2000,s.drift_2000,t.full_path FROM gap_stop t JOIN gap_still s USING(site)
        WHERE t.profile='drive' AND s.later_2000=1;
    CREATE VIEW gap_provenance AS
       SELECT s.site,s.profile,s.trace,e.span,e.channel,e.ordinal,e.previous_board,e.board,e.previous_host,e.host,e.shard,e.line
         FROM gap_stop s JOIN unified_events e USING(span,channel,ordinal,board) WHERE s.profile!='rxGap'
       UNION ALL
       SELECT s.site,s.profile,s.trace,e.span,e.channel,e.ordinal,e.previous_board,e.board,e.previous_host,e.host,e.shard,e.line
         FROM gap_stop s JOIN unified_stalls e USING(span,channel,ordinal,board) WHERE s.profile='rxGap';
    """)
    for sql,expected in [('count(*),count(distinct family) FROM gap_layouts',(532,123)),
        ('count(*),count(distinct site),count(distinct trace) FROM gap_stop',(128,32,96)),
        ('count(*) FROM gap_recurrence',(3,)),('count(*) FROM gap_provenance',(128,)),('count(*) FROM gap_packets',(368,)),
        ('count(distinct axis) FROM gap_axes',(16,)),('count(*) FROM gap_legs',(46,))]:
        actual=db.execute('SELECT '+sql).fetchone()
        require(actual==expected,str((sql,actual,expected)))
def build(o,old,out,digest):
    src = o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==digest,'source integrity')
    files = check(src)
    files[src/'SHA256SUMS'] = digest
    main = ''
    with tempfile.TemporaryDirectory(dir=out) as d:
        part = Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db, db:
            used = set()
            for file,key in sorted(files.items()):
                rel = file.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (rel,'gapstudy',file.stat().st_size,key))
                if file.suffix!='.csv':
                    continue
                name = file.relative_to(src).with_suffix('').as_posix().removeprefix(main)
                tag = tag_for(name)
                count,columns = table(db,file,tag)
                db.execute('INSERT INTO sources(path,table_name,rows,sha256) VALUES(?,?,?,?)',(rel,tag,count,key))
                db.executemany('INSERT INTO fields(table_name,field,origin) VALUES(?,?,?)',
                               [(tag,k,v) for k,v in columns.items()])
                used.add(name)
            require(set(KEYS)<=used and all(any(n.startswith(s+'/正式/') for n in used) for s in SCOPES),'tables incomplete')
            views(db,main)
            require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)], 'integrity')
            result = dict(files=db.execute('SELECT count(*) FROM files').fetchone()[0],
                csv_rows=db.execute('SELECT sum(rows) FROM sources').fetchone()[0],
                tables=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='table'").fetchone()[0],
                views=db.execute("SELECT count(*) FROM sqlite_schema WHERE type='view'").fetchone()[0],
                layers=len(used),missions=128,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
