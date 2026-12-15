"""Same in-motion handovers on existing P01–P30 with no change of trials or controller."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_rgb.inputs import require,sha,jsonl,write
from s2r_recheck.rgb_report import csv_write
from s2r_cycle.rooms import scenes
from .rgb_sim import ROOT,CASES,METHODS,trial
from .rgb_source import sources


def run(lab,folder):
    src=folder/'plan.json'
    prior=json.loads(src.read_bytes())
    for p,h in prior['code'].items():require(sha(ROOT/p)==h,'source')
    schedules,faults,meta=sources(lab,folder.parent)
    require(prior['raw_sha256']==meta['raw_sha256'],'inputs')
    layouts=scenes()
    require([s['id'] for s in layouts]==[f'P{i:02d}' for i in range(1,31)],'scene list')
    cases=['initial','imu','late']
    out=folder/'routes'
    out.mkdir()
    jobs=[(out,s,m,c,schedules['fused2'][CASES[c]:CASES[c]+36],faults)
          for s in layouts for c in cases for m in METHODS]
    write(folder/'route_plan.json',dict(plan=sha(src),code=sha(Path(__file__)),layouts=layouts,cases=cases,jobs=len(jobs)))
    records=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(trial,jobs):
            records.append(row)
            print(row['id'],row['case'],row['method'],row['decision_ms'],row['quiet_ms'],row['braked'],flush=True)
    write(folder/'routes.json',records)
    csv_write(folder/'routes.csv',records)
    print('total',len(records),'braked',sum(r['braked'] for r in records))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
