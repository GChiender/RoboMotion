"""Execute one isolated SE2 graph and compare it to its verified batch trace."""
import argparse,json,tempfile
from pathlib import Path
from . import fleet,fleet_check
from .proof import read,require,sha

PIN='fac57fa70c513d028226ca03c8f08c6e608716c468b6de38dfbb6af8cab9a96e'

def run(site,case):
    if case not in ('nominal','link') or not site.isalnum():
        raise ValueError('invalid simulation case')
    maps,_=fleet.design()
    if site not in maps:raise ValueError('unknown site')
    table=fleet.HERE/'fleet/核验/明细.csv'
    require(sha(table)==PIN,'receipt table changed')
    ref,=[r for r in read(table) if (r['site'],r['case'])==(site,case)]
    scene=maps[site]
    with tempfile.TemporaryDirectory(prefix='se2-patrol-') as d:
        root=Path(d)
        (root/site).mkdir()
        receipt=fleet.mission.simulate(scene,case,root/site)
        row=fleet_check.check_one((root,scene,case,receipt))
        require(row['verified'] and row['reported_passed'] and row['raw_sha256']==ref['raw_sha256']
                and row['status']==ref['status'],'unverified SE2 run')
        return dict(site=site,label=scene['label'],case=case,model='SE2',device=False,approved=False,
            **{k:row[k] for k in ('status','reason','receipts','panels','alarms',
                'home_error_m','stop_ms','stop_dist_m','raw_sha256')})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('site')
    p.add_argument('case',choices=['nominal','link'],nargs='?',default='nominal')
    try:v=run(**vars(p.parse_args()))
    except ValueError as error:p.error(str(error))
    print(json.dumps(v,ensure_ascii=False))
    raise SystemExit(0 if v['status']=='COMPLETED' else 3)
