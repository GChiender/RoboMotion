"""Frozen simulation run index and links to previous time assumptions."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DATABASE as SQLITE
ROOT=Path('视觉/画面联合复核01')
SCOPES=('motion','real','pipe','periodic')
KEYS={'时钟/动作时钟':'align','时钟/异常索引':'edges','periodic/正式/收包间隔':'stalls','periodic/正式/事件':'events','periodic/正式/各段':'epochs','periodic/正式/周期':'periods','periodic/正式/邻域':'cooccurrence','巡检/执行':'runs','巡检/到站':'stops','巡检/横穿':'zone','巡检/静止复核':'control',
      '恢复/巡检/等帧':'wait','恢复/巡检/到站':'wait_stops','恢复/巡检/横穿':'wait_zone',
      'motion/正式/整场':'motion','motion/正式/D逐轴差':'axes','motion/正式/分段':'segments',
      'real/正式/未冻结对照':'real','real/长周期/逐窗':'repeat','pipe/正式/收包原件':'packets',
      'pipe/正式/逐次交接':'handoff','pipe/正式/分段预算':'budget'}
def tag_for(name):
    return 'unified_'+KEYS.get(name,'raw_'+sha256(name.encode()).hexdigest()[:16])

def views(db,main):
    base=str(ROOT)+'/试验/'
    db.executescript(f"""
    CREATE UNIQUE INDEX unified_case ON unified_runs(site,profile);
    CREATE UNIQUE INDEX unified_photo ON unified_stops(site,profile,station);
    CREATE UNIQUE INDEX unified_zone_id ON unified_zone(site,profile);
    CREATE VIEW unified_patrol AS
        SELECT r.*,h.prior_both,h.label,h.family,h.full_path AS prior_path,
               f.path AS full_path,m.path AS exposures,z.entry_raw_ms,z.inside50_ms,z.body_before_ms,z.gap_mm
        FROM unified_runs r JOIN pairpath_patrol h ON h.site=r.site AND h.trace=r.parent_trace AND r.mode=h.mode
            AND r.shape_sha256=h.shape_sha256 AND r.route_sha=h.route_sha AND h.profile='rx20'
        JOIN files f ON f.path='{base}'||r.profile||'/4/ok/'||r.site||'/'||r.source AND f.sha256=r.trace
        JOIN files m ON m.path='{base}'||r.profile||'/4/ok/'||r.site||'/单穿/camera.npz' AND m.sha256=r.clock_sha
        LEFT JOIN unified_zone z ON r.site=z.site AND r.profile=z.profile;
    CREATE VIEW unified_visits AS
        SELECT v.*,p.family,p.full_path,f.path AS snapshot
        FROM unified_stops v JOIN unified_patrol p USING(site,profile)
        JOIN files f ON f.path=replace(p.full_path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.photo;
    CREATE VIEW unified_review AS SELECT * FROM unified_patrol
        WHERE qualified!=1 OR prior_both!=1 OR profile!='clean';
    CREATE VIEW unified_restore AS SELECT a.*,f.path AS full_path FROM unified_wait a
        JOIN files f ON f.path='{ROOT}/恢复/试验/'||a.profile||'/4/ok/'||a.site||'/'||a.source AND f.sha256=a.trace
        JOIN files h ON h.path='{ROOT}/恢复/试验/'||a.profile||'/4/ok/'||a.site||'/单穿/pause.npz' AND h.sha256=a.wait_sha;
    CREATE UNIQUE INDEX unified_evt ON unified_events(span,channel,"order");
    CREATE UNIQUE INDEX unified_stall ON unified_stalls(span,channel,"order");
    CREATE VIEW unified_clock_links AS
      SELECT a.key,a.segment,a.kind,a.span,a.channel,a."order",a.previous_board,a.board,a.board_gap,a.host_gap,
             e.before_shard,e.before_line,e.shard,e.line
      FROM unified_edges a JOIN unified_events e ON a.kind='board' AND a.span=e.span AND a.channel=e.channel
      AND a."order"=e."order" AND a.board=e.board AND a.previous_board=e.previous_board
      UNION ALL
      SELECT a.key,a.segment,a.kind,a.span,a.channel,a."order",a.previous_board,a.board,a.board_gap,a.host_gap,
             e.before_shard,e.before_line,e.shard,e.line
      FROM unified_edges a JOIN unified_stalls e ON a.kind='rx' AND a.span=e.span AND a.channel=e.channel
      AND a."order"=e."order" AND a.board=e.board AND a.previous_board=e.previous_board;
    CREATE VIEW unified_miss AS SELECT * FROM unified_patrol
        WHERE profile IN ('front','rear','both','startF','startR','releaseR','odd','cycle','four','seven') AND identified=0;
    """)
    for sql,expected in [('count(*) FROM unified_clock_links',(34,)),('count(*) FROM unified_align',(31,)),
        ('count(*),count(distinct site),count(distinct full_path) FROM unified_patrol',(448,32,448)),
        ('count(*) FROM unified_visits',(db.execute('select sum(visits) from unified_runs').fetchone()[0],)),
        ('count(*) FROM unified_restore',(64,)),('count(*) FROM unified_control',(64,)),
        ('count(*) FROM unified_patrol where profile="native" and requests=0 and complete=0',(32,))]:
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
                           (rel,'unified',file.stat().st_size,key))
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
                layers=len(used),missions=512,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
