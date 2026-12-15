"""Consolidate every lap. Derived SQLite can be rebuilt from the versioned CSV."""
import csv,json,sys,sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
from .inputs import require,write,sha
from s2r_cycle.rooms import extra,coupled

SOURCES=(('regular','v5','整圈摩擦对照'),('regular','center','整圈摩擦对照/center'),
         ('regular','slow','整圈摩擦对照/slow'),('new','v5','新图外推/base'),('new','center','新图外推/center'))


def distance(x,a,b):
    ab=b-a
    u=np.clip(((x-a)*ab).sum(axis=1)/np.maximum((ab*ab).sum(axis=1),1e-12),0.,1.)
    return np.linalg.norm(x-a-u[:,None]*ab,axis=1)


def summary(root,scenes,split,variant,sub,r):
    prefix=root/sub/f"mu_{round(r['mu']*100):03d}"
    trace=prefix/(r['id']+'.npz')
    meta=trace.with_suffix('.json')
    doc=json.loads(meta.read_text())
    scene=scenes[r['id']]
    points=np.array([scene['start']]+[a[1] for a in doc['tasks']])
    with np.load(trace) as f:p=f['plant']
    event_ids=np.array([e['index'] for e in doc['events']])
    idx=np.repeat(event_ids,10)[:len(p)]
    # At t=0 the state is from warmup, excluded. Each p[i-1] is available at t=20*i.
    idx=idx[1:]
    xy=p[:-1,:2]
    d=distance(xy,points[idx],points[idx+1])
    crossing=np.flatnonzero(d>.12)
    trip=doc['result']['trip_ms']
    if trip is not None:require(len(crossing) and trip==20*(int(crossing[0])+1),'unexpected trip')
    else:require(not len(crossing),'unchecked deviation')
    at=int(np.argmax(d)) if trip is None else trip//20-1
    return dict(split=split,variant=variant,layout=r['id'],name=scene['name'],mu=r['mu'],
        passed=int(r['validated']),reason=r['reason'],steps=r['actions'],accepted=r['accepted'],
        checks=r['checks'],sim_s=r['sim_s'],max_m=r['max_position'],max_deg=r['max_angle'],
        path_mm=1000*float(d[at]),path_ms=(at+1)*20,clearance_m=coupled.clearance(scene,xy[at]),
        stop_ms=r['stop_ms'],home_m=r['home_error'] if r['complete'] else None,
        changed_ticks=r.get('adjusted_ticks',0),trajectory=trace.relative_to(root).as_posix(),
        trajectory_sha256=sha(trace),decision_sha256=sha(meta))


def database(path,rows):
    with path.open('xb'):pass
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE patrol(split text, variant text, layout text, name text, mu real, passed integer, '
            'reason text, steps integer, accepted integer, checks integer, sim_s real, max_m real, max_deg real, '
            'path_mm real, path_ms integer, clearance_m real, stop_ms integer, home_m real, changed_ticks integer, '
            'trajectory text, trajectory_sha256 text, decision_sha256 text, PRIMARY KEY(variant,layout,mu))')
        db.executemany('insert into patrol values ('+', '.join(':'+k for k in rows[0])+')',rows)
        db.commit()
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        require(db.execute('PRAGMA integrity_check').fetchone()==('ok',),'integrity')
        db.row_factory=sqlite3.Row
        require([dict(r) for r in db.execute('select * from patrol order by rowid')]==rows,'DB readback')


def run(root,output,db):
    scenes={r['id']:r for r in extra()+json.loads((root/'新图外推/layouts.json').read_text())}
    rows=[];totals=[]
    for split,variant,sub in SOURCES:
        group=[summary(root,scenes,split,variant,sub,r) for r in json.loads((root/sub/'summary.json').read_text())]
        rows.extend(group)
        stats=dict(split=split,variant=variant,n=len(group),max_path_mm=max(x['path_mm'] for x in group),
            **{k:sum(x[k] for x in group) for k in ('passed','steps','accepted','checks')})
        totals.append(stats)
        print(stats)
    require(len(rows)==96,'trial count')
    database(db,rows)
    output.mkdir()
    write(output/'总计.json',totals)
    with (output/'整圈96.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
