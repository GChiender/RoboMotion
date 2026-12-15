"""Post-hoc diagnostic only. Check source freshness for the entire accepted action."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from .pose_gap_check import elapsed, export, write


def interrupted(times,a,b):
    times = [x for x in times if x<=b]
    return any(elapsed(times,t)>=60000 for t in range(a,b+1,20))


def run(root,output):
    plan=json.loads((root/'plan.json').read_text())
    prior=Path(plan['previous'])
    rows=list(csv.DictReader((root/'真值复核/逐回执.csv').open(encoding='utf-8-sig')))
    cache={}
    stats={}
    for r in rows:
        case,mode,sid=r['case'],'sparse_'+r['direction'],r['layout']
        k=case,mode,sid
        if k not in cache:
            path=prior if case=='regular' else root/case
            times=[t for t in range(60000,360000,60000) if case=='regular' or
                   (case=='single' and t!=180000) or (case=='every2' and t%120000==0) or
                   (case=='long' and t in (60000,300000))]
            doc=json.loads((path/mode/(sid+'.json')).read_text())
            start={v['index']:v['ms'] for v in doc['events'] if v['status']=='ACCEPTED'}
            cache[k]=times,start
        times,start=cache[k]
        a,b = start[int(r['index'])],int(r['ms'])
        if elapsed(times,b)!=int(r['elapsed_since_delivery_ms']):
            raise ValueError('delivery time')
        r.update(start_ms=a,span_hold=int(interrupted(times,a,b)))
        stats.setdefault(case,Counter())
        if r['span_hold']:
            stats[case][r['status']]+=1
    export(output/'动作时窗.csv',rows)
    write(output/'动作时窗.json',stats)
    print(stats)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
