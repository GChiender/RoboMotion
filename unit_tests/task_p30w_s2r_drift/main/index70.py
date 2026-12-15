"""Combine the repeat and historical checks by layout, never replacing an early refusal."""
from pathlib import Path
from collections import Counter
from contextlib import closing
from hashlib import sha256
import sqlite3,sys
import numpy as np
from s2r_drift.catalog import table,put,require
from s2r_drift.run import load,sha
from s2r_dispatch.collate import read,csv_out

def key(r):
    return r['site'],r['model'],r['scenario']

def main(base,earlier,root,out):
    maps=read(base/'全部环境.csv')
    require(len(maps)==len(set(r['occupancy'] for r in maps))==70,'occupancy')
    matrix=read(root/'layouts/check.csv')+read(root/'repeat/check.csv')
    post=read(root/'diagonal/check.csv')
    failed={key(r) for r in matrix if not r['onset']}
    require(len(matrix)==len(set(map(key,matrix)))==280 and len(post)==16 and failed==set(map(key,post)),'matrix')
    original={key(r):r for r in read(earlier/'任务.csv') if r['part']=='持续检查' and
              r['scenario'] in ('common','common_slow')}
    require(len(original)==28 and all(original[key(r)]==r for r in matrix if key(r) in original),'matched repeat')
    out.mkdir()
    records=[]
    for m in maps:
        runs=[r for r in matrix if r['site']==m['site']]
        extra=[r for r in post if r['site']==m['site']]
        require(len(runs)==4,'incomplete site')
        rec={k:m[k] for k in ('site','label','family','challenge','metres','occupancy')}
        for name,rows in [('original',runs),('diagonal',extra)]:
            selected=[r for r in rows if r['onset']]
            record=dict(attempts=len(rows),refused=len(rows)-len(selected),exposed=len(selected),
                        held=sum(v['reason']=='inertial_motion' and not v['restart'] for v in selected),
                        peak_mm=max((float(v['peak_mm']) for v in selected),default=None),
                        lag_ms=max((int(v['lag_ms']) for v in selected),default=None))
            rec.update({name+'_'+k:v for k,v in record.items()})
        records.append(rec)
    csv_out(out/'环境复核.csv',records)
    for name,rows in [('fixed',matrix),('posthoc',post)]:
        sequences=set()
        exp=[r for r in rows if r['onset']]
        for r in exp:
            d=root/('diagonal' if name=='posthoc' else 'layouts' if r['site']<'P81' else 'repeat')
            f=d/r['scenario']/r['source']
            p=f/load(f/'result.json')['name']/'trace.npz'
            require(sha(p)==r['trace'],'trace')
            with np.load(p) as z:
                i=int(r['imu_alarm'])//20
                require(not np.any(z['command'][i:]) and not np.any(z['requested'][i:]),'after alarm')
                sequences.add(sha256(z['plant'].tobytes()).hexdigest())
            require(r['imu_alarm']==r['review_ms'] and not r['restart'] and
                    (not r['first80_ms'] or int(r['first80_ms'])>int(r['lag_ms'])>=0),'decision')
        print(name,len(rows),'exposed',len(exp),'layouts',len(set(x['site'] for x in exp)),
             'plant',len(sequences),'crossings',sum(bool(r['first80_ms']) for r in exp))
        for field in ('lag_ms','peak_mm','alarm_mm'):
            values=[float(r[field]) for r in exp]
            print(field,min(values),max(values))
    db=out/'环境复核.sqlite3'
    with closing(sqlite3.connect(db)) as cx,cx:
        put(cx,'fixed',matrix)
        put(cx,'posthoc',post)
        put(cx,'geometry',read(root/'geometry.csv'))
        put(cx,'sites',records)
        for name in ['fixed','posthoc']:
            cx.execute(f'create unique index ix_{name} on {name}(site,model,scenario)')
        cx.execute('create unique index ix_sites on sites(occupancy)')
        require(cx.execute('select count(*),sum(original_exposed),sum(original_held),sum(diagonal_held) from sites').fetchone()==(70,264,264,16),'result')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'db')
    print('repeated rows identical',len(original),'db',sha(db))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
