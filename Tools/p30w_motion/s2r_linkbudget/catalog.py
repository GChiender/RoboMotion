"""Closed loop diagnostics alongside the prior simulation and dispatch index."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3,tempfile
from s2r_frontier.bundle import safe_copy,table,require,check,sha
from .recover import DB as SQLITE
ROOT=Path('视觉/双摄预算01')
SCOPES=('source','prefix','speed')
KEYS={'诊断/阶段':'pairs','诊断/汇总':'summary','诊断/预算':'limit','诊断/相位':'phase',
      '实拍/计时':'timed','巡检/执行':'patrol','巡检/到站':'visits','巡检/横穿':'crossing',
      '边界/整拍':'aligned','边界/迟到':'late','source/正式/分路':'sides','prefix/正式/复验':'policy',
      'speed/正式/run/逐对':'run','speed/正式/hold/逐对':'hold','调度/摘要':'queue'}
def tag_for(name):return 'bgt_'+KEYS.get(name,'file_'+sha256(name.encode()).hexdigest()[:16])
def views(db,main):
    prefix=ROOT.as_posix()
    db.executescript(f"""
    CREATE UNIQUE INDEX bgt_pair ON bgt_pairs(mode,seq);
    CREATE UNIQUE INDEX bgt_site ON bgt_patrol(site);
    CREATE UNIQUE INDEX bgt_receipt ON bgt_visits(site,station);
    CREATE VIEW bgt_link AS SELECT a.site,g.label,g.family,a.mode,a.complete,a.qualified,
         a.home_mm,a.home_deg,a.prior_mm,a.checked,a.end_ms,a.max_age_ms,l.fault_ms,l.active,
         l.travel_mm,l.yaw_deg,l.zero_ms,l.last_ms,x.path AS full_trace,y.path AS late_trace
      FROM bgt_patrol a JOIN bgt_late l USING(site) JOIN gap_layouts g ON g.site=a.site AND g.shape=a.shape_sha256
        JOIN files x ON x.path='{prefix}/试验/pauseC/4/ok/'||a.site||'/'||a.source AND x.sha256=a.trace
        JOIN files y ON y.path='{prefix}/迟到/试验/pauseC/4/ok/'||l.site||'/'||l.source AND y.sha256=l.trace
      WHERE l.baseline=a.trace;
    CREATE VIEW bgt_bound AS
      SELECT l.seq,l.after_dq,l.after_rear,l.work_after_rx,l.work_if_dq45_tx20,
           a.end AS observed_ready,p.end AS assumed_ready,a.slack AS measured_slack,p.min_slack AS worst_slack
      FROM bgt_limit l JOIN bgt_pairs a USING(seq) JOIN bgt_pairs p USING(seq)
      WHERE a.mode='native' AND p.mode='proposal';
    CREATE VIEW bgt_critical AS
      SELECT * FROM bgt_bound WHERE work_after_rx<0 OR worst_slack<=5500000;
    """)
    for sql,target in [('count(*) FROM bgt_pairs',52940),('count(*) FROM bgt_link',32),
        ('count(*) FROM bgt_visits',96),('count(*) FROM bgt_aligned',2),('count(*) FROM bgt_queue',30),
        ('count(*) FROM bgt_bound',5293),('min(worst_slack) FROM bgt_bound',5004812),
        ('count(*) FROM bgt_timed',8),('count(*) FROM gap_layouts',532),('count(*) FROM spt_missing WHERE clip="D12"',41)]:
        require(db.execute('SELECT '+sql).fetchone()==(target,),sql)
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
                           (rel,'linkbudget',file.stat().st_size,key))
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
                layers=len(used),missions=66,new_layouts=0,layouts=532)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
