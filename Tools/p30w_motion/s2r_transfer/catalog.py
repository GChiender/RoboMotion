"""Rebuildable local catalog of simulation records only."""
import csv,json,sqlite3,sys
from pathlib import Path
from s2r_rgb.inputs import require,sha

BATCHES=('定位扰动01','漂移复核01','参考断流01','参考超期01')


def read(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))


def join(first,second):
    def key(r):return tuple(r[k] for k in ('segment','model','phase','joint'))
    mapping={key(r):r for r in second}
    require(len(mapping)==len(second)==len(first) and set(mapping)==set(map(key,first)),'duplicate or missing axis')
    return [{**r,**mapping[key(r)]} for r in first]


def circuits(vision):
    result=[]
    for batch,count in zip(BATCHES,(48,24,36,60)):
        rows=[]
        src=vision/batch
        timeout=batch==BATCHES[-1]
        for r in read(src/('独立核验.csv' if timeout else '真值复核/逐圈.csv')):
            if r.get('case')=='regular':continue
            if timeout:
                path=src/r['policy']/r['mode']/(r['layout']+'.npz')
                label=r['policy']+'/'+r['mode']
                ok=int(r['completed']) and not int(r['false'])
                trip=r['trip']
                ref=r['trace_sha256']
            else:
                path=src/r['trajectory']
                label=r['case']+('/'+r['direction'] if 'direction' in r else '')
                ok=int(r['truth_pass'])
                trip=''
                ref=r.get('sha256') or r['trajectory_sha256']
            require(path.resolve().is_relative_to(src.resolve()) and path.stem==r['layout'] and sha(path)==ref,'trace')
            decision=sha(path.with_suffix('.json'))
            require(r.get('decision_sha256',decision)==decision,'decisions')
            doc=json.loads(path.with_suffix('.json').read_text())
            require(doc['result']['accepted']==int(r['accepted']),'acceptance')
            rows.append(dict(batch=batch,profile=label,layout=r['layout'],truth_complete=int(ok),
                reviewed=int(bool(trip)),expired_ms=trip,accepted=int(r['accepted']),
                false_accept=int(r['false'] if timeout else r['false_accept']),
                peak_dev_mm=float(r['peak_dev_mm']),trajectory=path.relative_to(vision).as_posix(),
                trace_sha256=ref,decision_sha256=decision))
        require(len(rows)==count and len({r['layout'] for r in rows})==6,'denominator')
        result.extend(rows)
    require(len({r['trajectory'] for r in result})==len(result),'duplicate source')
    return result


def export(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def store(db,cases,axes):
    with db.open('xb'):pass
    con=sqlite3.connect(db)
    with con:
        for table,rows,pk in [('runs',cases,'trajectory'),('axes',axes,'segment,model,phase,joint')]:
            fields=list(rows[0])
            require(all(x.isidentifier() for x in fields),'columns')
            defs={k:'REAL' for k in ('real_ms','sim_ms','real_minus_sim_ms','rmse','limit','peak_dev_mm')}
            defs.update({k:'INTEGER' for k in ('truth_complete','reviewed','expired_ms','accepted','false_accept',
                                      'command_ns','passed','sample_within_4ms','interval_within_4ms')})
            cols=', '.join(f'"{k}" {defs.get(k,"TEXT")}' for k in fields)
            con.execute(f'CREATE TABLE {table}({cols},PRIMARY KEY ({pk}))')
            markers=','.join('?' for _ in fields)
            con.executemany(f'INSERT INTO {table} VALUES({markers})',
                 [tuple({'True':1,'False':0,'':None}.get(r[k],r[k]) for k in fields) for r in rows])
    con.close()
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    require(con.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'sqlite')
    observed=con.execute('SELECT count(*),sum(reviewed),sum(truth_complete),sum(false_accept) FROM runs').fetchone()
    pairs=con.execute("""SELECT count(*),count(real_minus_sim_ms),sum(sample_within_4ms),sum(interval_within_4ms)
        FROM axes WHERE model='lag6' AND segment IN ('C79','C184','D27') AND phase='release'""").fetchone()
    require(observed[:2]==(168,24) and pairs==(48,18,16,11),'summary')
    print('circuits, reviewed, complete, false receipts',observed,'axes, paired, point, interval',pairs)
    con.close()


def run(vision,exp,out,db):
    cases=circuits(vision)
    folder=exp/'等效滞后'
    axes=join(read(folder/'分段逐轴.csv'),read(folder/'边沿时延.csv'))
    require(len(axes)==320,'axes')
    out.mkdir()
    export(out/'巡检168.csv',cases)
    export(out/'逐轴320.csv',axes)
    store(db,cases,axes)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
