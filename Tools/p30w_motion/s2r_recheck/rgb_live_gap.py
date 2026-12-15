"""Measure uncovered time between the expiry of one valid result and the next."""
from pathlib import Path
import sys
from s2r_rgb.inputs import jsonl,write,MS,require,describe,sha
from .rgb_report import csv_write

def missing(prev,stamp):
    require(not prev['invalid'] and prev['ready_ns']<=stamp,'invalid interval')
    return max(0,stamp-prev['ready_ns']+prev['age_ns']+prev['conversion_ns']-250*MS)

def run(folder):
    table=[]
    metrics={}
    for mode in ['async','serial']:
        path=folder/(mode+'_queue.jsonl')
        rows=jsonl(path)
        metrics[mode]=dict(source_sha256=sha(path))
        for key in ['first','full']:
            samples=[]
            for p,r in zip(rows,rows[1:]):
                a=p[key]; b=r[key]
                require(not b['invalid'],'invalid current')
                delay=missing(a,b['ready_ns'])
                budget=a['ready_ns']-a['age_ns']-a['conversion_ns']+250*MS-r['rx']
                table.append(dict(mode=mode,stage=key,after_batch=p['batch'],uncovered_ns=delay,
                                budget_after_pair_rx_ns=budget,actual_ns=b['ready_ns']-r['rx']))
                samples.append(delay/MS)
            metrics[mode][key]=dict(intervals=len(samples),expired=sum(x>0 for x in samples),
                     uncovered_s=sum(samples)/1000,uncovered_ms=describe(samples),
                     worst_after=samples.index(max(samples)))
    budgets=[v['budget_after_pair_rx_ns']/MS for v in table[:len(rows)-1]]
    metrics['remaining_after_rx_ms']=dict(describe(budgets),minimum=min(budgets),negative=sum(v<0 for v in budgets))
    metrics['code']=sha(Path(__file__))
    csv_write(folder/'空档.csv',table)
    write(folder/'空档.json',metrics)
    print(metrics)


if __name__=='__main__':run(Path(sys.argv[1]))
