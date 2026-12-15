"""Local, rebuildable mission ledger linking per-site visits and ordered review positions."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,sqlite3,json
from .orders import audit,EXPECTED
from .mission import read,HERE,PARENT,require,sha,dispatch
from s2r_frontier.bundle import table,safe_copy

def validate(base):
    raw=PARENT/'main/核验'
    accepted=list(dispatch.plan()[1])
    runs=read(base/'复跑/复跑.csv')
    receipts=read(base/'排单/队列.csv')
    native=read(dispatch.HOME/'巡检/执行.csv')
    fault=read(raw/'复核.csv')+read(raw/'前进.csv')
    proof={(r['site'],r['profile']):(r['trace'],r['reason']) for r in
           runs+fault+[v for v in native if v['profile']=='native']}
    require(len(proof)==192 and len(receipts)==142 and len(accepted)==28,'incomplete proof')
    positions=set()
    for i,r in enumerate(receipts):
        sites=accepted[::-1] if i==1 else accepted
        require(audit(r,sites,proof) and (r['profile']=='pauseC')==(i<2),'order')
        if i>=2: positions.add((r['profile'],int(r['position'])))
    require(positions=={(k,j+1) for k in EXPECTED if k!='pauseC' for j in range(28)},'coverage')
    return set(accepted)

def build(base,out):
    approved=validate(base)
    catalog=base/'巡检.sqlite3'
    require(sha(catalog)==json.loads((base/'回读.json').read_text())['sqlite_sha256'],'catalog')
    require(not out.exists() and not out.is_symlink(),'file exists')
    with TemporaryDirectory() as tmp:
        new=Path(tmp)/out.name
        with closing(sqlite3.connect(new.as_uri(),uri=True)) as db,db:
            db.execute('ATTACH DATABASE ? AS project',(catalog.as_uri()+'?mode=ro&immutable=1',))
            db.execute('CREATE TABLE provenance(name TEXT PRIMARY KEY, rows INTEGER, sha256 TEXT)')
            db.execute("INSERT INTO provenance VALUES('巡检.sqlite3',NULL,?)",(sha(catalog),))
            for name,rel in [('missions','复跑/复跑.csv'),('visits','复跑/到站.csv'),('orders','排单/队列.csv')]:
                count,_=table(db,base/rel,name)
                db.execute('INSERT INTO provenance VALUES(?,?,?)',(rel,count,sha(base/rel)))
            db.execute('CREATE TABLE eligible(site TEXT PRIMARY KEY)')
            db.executemany('INSERT INTO eligible VALUES(?)',[(s,) for s in sorted(approved)])
            db.executescript("""
            CREATE UNIQUE INDEX jobs ON missions(site);
            CREATE UNIQUE INDEX panels ON visits(site,station);
            CREATE TABLE maps AS SELECT site,label,family,shape FROM project.gap_layouts ORDER BY site;
            CREATE VIEW patrol AS SELECT site,label,family,m.mode,m.end_ms,m.checked,m.home_mm,m.home_deg,
                m.trace,m.rgb_sha, i.site IS NOT NULL AS eligible
                FROM maps a JOIN missions m USING(site) LEFT JOIN eligible i USING(site) WHERE a.shape=m.shape_sha256;
            CREATE VIEW stops AS SELECT profile,reason,count(*) AS orders,min(position) AS first_fault,
                max(position) AS last_fault,sum(pending) AS pending FROM orders WHERE state='REVIEW'
                GROUP BY profile,reason;
            """)
            require(db.execute('SELECT count(*),sum(eligible),sum(checked) FROM patrol').fetchone()==(32,28,141341),'missions')
            require(db.execute('SELECT count(*),sum(within) FROM visits').fetchone()==(96,96),'visits')
            require(db.execute('SELECT count(*),sum(orders) FROM stops').fetchone()==(5,140),'responses')
            require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'database')
        safe_copy(new,out)
    return sha(out)

if __name__=='__main__':
    target=HERE/'调度复核.sqlite3'
    if sys.argv[1]=='build':print(build(HERE,target))
    elif sys.argv[1]=='verify':
        with TemporaryDirectory() as d:require(build(HERE,Path(d)/target.name)==sha(target),'changed index')
        print('MATCH 142 queues')
    else:raise ValueError('mode')
