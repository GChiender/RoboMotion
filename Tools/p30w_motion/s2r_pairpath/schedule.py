"""Offline evidence queue for *one registered phase*. No model calls or live adapters."""
import json,sys,sqlite3
from pathlib import Path
from contextlib import closing
from .dispatch import submit
from .response import HERE,sha,require,save,load
from .window import IDS
from s2r_camloop.dispatch import submit as original

def plan():
    database=HERE/'巡检.sqlite3'
    require(sha(database)==load(HERE/'回读.json')['sqlite_sha256'],'catalog digest')
    with closing(sqlite3.connect(database.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        data=[dict(r) for r in db.execute("""
          SELECT w.site,w.family,w.label,w.grid_cm,w.shape_sha256,
             a.mode,a.prior_both,a.qualified AS rx20_pass,b.qualified AS phase14_pass,
             c.qualified AS zeroDQ_pass,n.complete AS historical_pass
          FROM aisle_worlds w LEFT JOIN pairpath_patrol a
             ON w.site=a.site AND w.shape_sha256=a.shape_sha256 AND a.profile='rx20'
          LEFT JOIN pairpath_patrol b ON a.site=b.site AND b.profile='rx20p14'
          LEFT JOIN pairpath_patrol c ON a.site=c.site AND c.profile='zeroDQ'
          LEFT JOIN camloop_patrol n ON a.site=n.site AND n.profile='native'
          ORDER BY w.site""")]
    registered=[r for r in data if r['mode'] is not None]
    require(len(data)==532 and len({r['grid_cm'] for r in data})==532
        and len({r['shape_sha256'] for r in data})==532
        and tuple(r['site'] for r in registered)==IDS,'layout binding')
    # Select by the previous exclusion list alone, before looking at current outcomes.
    sites=[]
    for r in data:
        r['queue']='not_in_batch' if r['mode'] is None else 'offline_test' if r['prior_both']==1 else 'held_by_prior'
        if r['queue']=='offline_test':sites.append(r['site'])
    require(len(sites)==28,'prior review')
    return data,sites

def run(profile):
    data,sites=plan()
    if profile=='native':
        report=original(profile,sites)
    elif profile in ('rx20','rx20p14'):
        report=submit(profile,sites)
    else:raise ValueError('only registered full-coverage profiles')
    return dict(report,independent_simulated_sites=True,transit_between_sites=False,held_by_prior=[
        r['site'] for r in data if r['queue']=='held_by_prior'])

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='catalog':
        save(Path(sys.argv[2]),'环境清单',plan()[0])
    else:
        result=run(mode)
        print(json.dumps(result,indent=2,ensure_ascii=False))
        sys.exit(0 if result['state']=='COMPLETED' else 3)
