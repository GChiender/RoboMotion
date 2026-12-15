"""Per-placement and joint-loss tables, with separate occupied and unknown counts."""
from collections import defaultdict
from contextlib import closing
import sqlite3
from .mask_model import require,sha

DB='索引.sqlite3'
NAMES=('工单来源','机位','逐束','失束','临近时序','机位汇总','压力汇总')
TABLES=('source','positions','rays','loss','motion','by_mount','by_loss')
COUNTS=(34,816,48960,3808,2992,24,112)

def groups(rows,*keys):
    by=defaultdict(list)
    for r in rows:by[tuple(r[k] for k in keys)].append(r)
    for g,items in sorted(by.items()):
        require(len(items)==len({r['site'] for r in items})==34,'group')
        yield dict(zip(keys,g)),items

def stats(positions,losses):
    placements=[]
    for g,items in groups(positions,'model','z','mount'):
        r=dict(**g,jobs=len(items))
        for k in ('masked','front_blind','trunk','leg','wheel','ideal_short','short','hidden_short'):
            r['avg_'+k]=round(sum(x[k] for x in items)/34,4)
        for k in ('ideal_alarm','alarm','clear_alarm','strict','clear_strict'):
            r[k]=sum(x[k] for x in items)
        r['min_body_m']=min(x['nearest_self_m'] for x in items)
        r['missing']=','.join(x['site'] for x in items if not x['alarm']) or '-'
        placements.append(r)
    stresses=[]
    for g,items in groups(losses,'model','view','condition'):
        r=dict(g)
        for k in ('samples','range','clear','range_strict','clear_strict','range_three','clear_three'):
            r[k]=sum(x[k] for x in items)
        for arm in ('range','clear'):
            require(r[arm]<=r[arm+'_three']<=r[arm+'_strict']<=r['samples'],'veto')
        stresses.append(r)
    return placements,stresses

def index(path,tables):
    require(tuple(map(len,tables))==COUNTS,'coverage')
    with closing(sqlite3.connect(path)) as db,db:
        for tag,rows in zip(TABLES,tables,strict=True):
            columns=[]
            for k,v in rows[0].items():
                kind='TEXT' if isinstance(v,str) else 'INTEGER' if isinstance(v,int) else 'REAL'
                columns.append(f'"{k}" {kind} NOT NULL')
            require(all(list(r)==list(rows[0]) for r in rows),'order')
            db.execute(f'CREATE TABLE {tag} ('+','.join(columns)+')')
            db.executemany(f'INSERT INTO {tag} VALUES ('+','.join('?'*len(columns))+')',
                           (tuple(r.values()) for r in rows))
        db.executescript("""
        CREATE UNIQUE INDEX u_src ON source(site);
        CREATE UNIQUE INDEX u_pos ON positions(site,model,z,mount);
        CREATE UNIQUE INDEX u_ray ON rays(site,z,mount,deg);
        CREATE UNIQUE INDEX u_loss ON loss(site,model,view,condition);
        CREATE UNIQUE INDEX u_motion ON motion(site,model,ms,z,mount);
        CREATE VIEW model_pair AS
          SELECT a.site,a.z,a.mount,a.deg,a.proxy_mask,a.mesh_mask,a.proxy_short,a.mesh_short,
                 s.reference,s.empty FROM rays a JOIN source s ON a.site=s.site AND a.ms=s.capture_ms;
        """)
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        require(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'integrity')
        require(db.execute('SELECT COUNT(*) FROM model_pair').fetchone()==(48960,),'trace join')
        for kind in ('proxy','mesh'):
            query=f"""SELECT COUNT(*) FROM positions p JOIN
            (SELECT site,z,mount,SUM({kind}_mask) AS masks,SUM({kind}_short) AS hits
             FROM model_pair GROUP BY site,z,mount) USING(site,z,mount)
            WHERE p.model=? AND p.masked=masks AND p.short=hits"""
            require(db.execute(query,(kind,)).fetchone()==(136,),'beam sums')
    return sha(path)
