"""Read sealed station artifacts, verify their links, and append to a private SQLite copy."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import tempfile

from s2r_frontier.bundle import safe_copy, table, require, check, sha
from .recover import DATABASE as SQLITE

ROOT = Path('视觉/逐站复核01')
EVENTS = ('absent','common','copy','late','ok','red','stale','trip')
RUNS = {'原路':'base', '延长':'extended'}
for event in EVENTS:
    for mode in ('hybrid','gpt'):
        RUNS[f'接点/{event}/{mode}'] = f'{event}_{mode}'
KEYS = {'复核/地图':'rooms','复核/配对':'pairs','复核/检查':'checks',
        '复核/接点运行':'replays','复核/架构配对':'providers','复核/逐项签收':'receipts','复核/逐站接点':'contacts'}
for folder,tag in RUNS.items():
    KEYS[folder+'/核验/单穿'] = tag
    KEYS[folder+'/核验/单穿签收'] = tag+'_votes'
SCOPES = ('drive','timing','loc','lateral')
LABELS = {
    '片段':'clips','脉冲':'pulses','切换':'modes','响应':'responses','影像':'frames',
    '手柄':'pad','缺口':'gaps','逐轴':'axes','持续':'steady','负载':'load','全程':'runs',
    '标定全程':'fit_runs','标定持续':'fit_steady','标定逐轴':'fit_axes','标定负载':'fit_load',
    '后段核验':'tail','匹配':'match','分位':'quantiles','删一图':'omissions','帧时钟':'clock',
    '评分':'scores','对照':'control','评分时钟':'score_clock','全段':'runs','分段':'windows','静默':'silent','轮切换前':'before_switch',
}


def tag_for(name):
    if name in KEYS:
        return 'station_'+KEYS[name]
    scope,sep,leaf = name.partition('/正式/')
    require(sep and scope in SCOPES and leaf, 'unexpected CSV '+name)
    # Late analysis tables still get a deterministic name, independent of import order.
    suffix = LABELS.get(leaf) or 'extra_'+sha256(leaf.encode()).hexdigest()[:16]
    return 'station_'+scope+'_'+suffix


def views(db, main):
    for suffix, name in [('', 'all'), ('_votes', 'votes')]:
        selects = []
        headers = set()
        for folder, tag in RUNS.items():
            table_name = 'station_'+tag+suffix
            headers.add(tuple(r[1] for r in db.execute('PRAGMA table_info('+table_name+')')))
            selects.append(f"SELECT '{folder}' AS trial_root, r.* FROM {table_name} r")
        require(len(headers)==1, 'inconsistent run columns')
        db.execute('CREATE VIEW station_'+name+' AS '+' UNION ALL '.join(selects))
    # All interpolated names and prefixes derive from the constants above.
    db.executescript(f"""
    CREATE UNIQUE INDEX station_site ON station_rooms(site);
    CREATE UNIQUE INDEX station_receipt ON station_receipts(site,event,provider);
    CREATE UNIQUE INDEX station_replay ON station_replays(source);
    CREATE UNIQUE INDEX station_contact ON station_contacts(site,event,provider,station);
    CREATE UNIQUE INDEX station_pair ON station_pairs(site);
    CREATE UNIQUE INDEX station_check ON station_checks(site,variant);
    CREATE UNIQUE INDEX station_pulse ON station_timing_pulses(clip,pulse);
    CREATE UNIQUE INDEX station_response ON station_timing_responses(clip,pulse,channel,edge);
    CREATE VIEW station_worlds AS SELECT * FROM foresight_worlds UNION ALL
        SELECT site,label,family,grid_cm,shape_sha256 FROM station_rooms;
    CREATE VIEW station_patrol AS
        SELECT r.*, h.family,h.label,h.east,f.bytes,f.path,c.path AS case_path,l.path AS review_path,
           j.path AS frames_path,a.path AS actuator_path, d.path AS contact_path,u.event,
           CASE WHEN r.trial_root LIKE '接点/%' THEN '接点' ELSE r.trial_root END AS variant,
           1 AS offline,'REVIEW' AS deployment
        FROM station_all r JOIN station_rooms h USING(site)
        CROSS JOIN files f ON f.path='{ROOT}/{main}'||r.trial_root||'/'||r.source AND f.sha256=r.trace
        CROSS JOIN files c ON c.path=replace(f.path,r.site||'_sr9_flat_clean/trace.npz','case.json') AND c.sha256=r.case_sha
        CROSS JOIN files l ON l.path=replace(f.path,'trace.npz','review.json') AND l.sha256=r.log
        CROSS JOIN files j ON j.path='{ROOT}/{main}'||r.trial_root||'/单穿/'||r.batch||'/medium/'||r.kind||
            '/lookout/mask/alert/'||r.site||'-rgb.npz' AND j.sha256=r.rgb
        CROSS JOIN files a ON a.path=replace(j.path,'mask/alert/'||r.site||'-rgb.npz',r.site||'-stand.npz') AND a.sha256=r.stand
        LEFT JOIN station_replays u ON u.source=r.trial_root||'/'||r.source AND u.trace=r.trace
             AND u.provider=r.provider AND u.site=r.site AND r.trial_root='接点/'||u.event||'/'||u.provider
        LEFT JOIN files d ON d.path=replace(a.path,'-stand.npz','-contact.json') AND d.sha256=u.contact_sha
        WHERE r.device=0 AND r.signed<=r.steps;
    CREATE VIEW station_tours AS
        SELECT r.site,r.provider,r.path,r.trace,r.rgb,r.log,r.qualified,r.deployment,
               f.path AS receipt,f.sha256 AS receipt_sha
        FROM station_patrol r CROSS JOIN files f
        ON f.path='{ROOT}/{main}全图签收/'||r.site||'.json'
        WHERE r.trial_root='原路';
    CREATE VIEW station_stations AS
        SELECT v.*,r.provider,r.event,r.variant AS route_variant,r.path,r.reason,f.path AS photo,
            x.delay_ms,x.approved,x.reason AS contact_reason
        FROM station_votes v JOIN station_patrol r USING(trial_root,site,batch,trace)
        CROSS JOIN files f ON f.path=replace(r.path,'trace.npz','station'||v.station||'.png') AND f.sha256=v.image
        LEFT JOIN station_contacts x ON x.site=v.site AND x.station=v.station AND x.provider=r.provider
          AND x.event=r.event AND x.photo=v.image AND x.action=v.action;
    CREATE VIEW station_gate AS
        SELECT b.*,r.path,r.contact_path,r.frames_path,r.review_path,r.deployment
        FROM station_receipts b JOIN station_patrol r USING(site,provider,event,trace)
        CROSS JOIN files f ON f.path=r.contact_path AND f.sha256=b.digest
        WHERE r.reason=b.reason AND r.signed=b.signed;
    CREATE VIEW station_routes AS
        SELECT p.*,a.path AS base_path,b.path AS extended_path,
               x.final_deg AS base_deg,y.final_deg AS extended_deg
        FROM station_pairs p JOIN station_patrol a ON a.site=p.site AND a.variant='原路' AND a.trace=p.baseline
        JOIN station_patrol b ON b.site=p.site AND b.variant='延长' AND b.trace=p.extended
        JOIN station_checks x ON x.site=p.site AND x.variant=a.variant
        JOIN station_checks y ON y.site=p.site AND y.variant=b.variant;
    CREATE VIEW station_lateral AS
        SELECT a.*,t.pulse,t.enter_ms,t.leave_ms,t.leg_lo_ms,t.leg_hi_ms,
               c.status AS clip_status,c.board_gaps,c.host_gaps
        FROM station_lateral_runs a JOIN station_timing_pulses t
          ON a.clip=t.clip AND a."on"=t.start_ns AND a."off"=t.stop_ns
        JOIN station_timing_clips c ON c.clip=t.clip WHERE t.pairing='paired';
    """)
    for query, expected in [
        ('count(*),count(distinct site),count(distinct grid_cm),count(distinct shape_sha256) FROM station_worlds',(500,)*4),
        ('count(*),count(distinct path),count(distinct site),count(contact_path) FROM station_patrol',(96,96,32,32)),
        ('count(*),count(distinct site) FROM station_routes',(32,32)),
        ('count(*),count(distinct event),count(distinct provider) FROM station_gate',(32,8,2)),
        ('count(*),count(distinct photo),count(contact_reason) FROM station_stations',(260,260,68)),
        ('count(*),count(distinct receipt),sum(qualified) FROM station_tours',(32,32,32)),
        ('count(*) FROM station_votes',(260,)),
        ('count(*) FROM station_timing_responses',(656,)),
        ('count(*),count(distinct clip) FROM station_lateral',(db.execute('SELECT count(*) FROM station_lateral_runs').fetchone()[0],4))
    ]:
        got = db.execute('SELECT '+query).fetchone()
        require(got==expected, query+' returned '+str(got))


def build(o,old,out,digest):
    src = o/ROOT
    require(sha(old)==SQLITE and sha(src/'SHA256SUMS')==digest,'source integrity')
    files = check(src)
    files[src/'SHA256SUMS'] = digest
    main = 'main/' if (src/'main/复核/地图.csv').is_file() else ''
    with tempfile.TemporaryDirectory(dir=out) as d:
        part = Path(d)/'巡检.sqlite3'
        safe_copy(old,part)
        with closing(sqlite3.connect(part)) as db, db:
            used = set()
            for file,key in sorted(files.items()):
                rel = file.relative_to(o).as_posix()
                db.execute('INSERT INTO files(path,groupset,bytes,sha256) VALUES(?,?,?,?)',
                           (rel,'station',file.stat().st_size,key))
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
                layers=len(used),missions=96,new_layouts=32,layouts=500)
        safe_copy(part,out/part.name)
        result['sqlite_sha256'] = sha(part)
    return result
