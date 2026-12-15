"""Separate physical repeats, capped requests and static risk from offline admission."""
from pathlib import Path
import sys
from collections import Counter
from .audit import read,save,load,require,OLD,HERE
from .study import run,SIDES,LAGS
from .admission import assess,complete


def stats(runs):
    def total(key):return sum(int(r[key]) for r in runs)
    return dict(runs=len(runs),returned=total('strict'),accepted=total('accepted'),
        timeouts=sum(r['reason']=='hold_timeout' for r in runs),stopped=total('all_still'),
        overlap=sum(float(r['overlap_ms'])>0 for r in runs),upper=sum(float(r['high_ms'])>0 for r in runs),
        conflict=total('intersect'),invalid=len(runs)-total('world_valid'),twice=total('two_pass'),
        extras=sum(r['reason'] not in ('complete','hold_timeout') for r in runs),
        min_gap_mm=min((float(r['gap_mm']) for r in runs if r['gap_mm']),default=None))


def evaluate(root,out):
    cfg=load(root/'设计.json')
    rows=read(out/'任务.csv')
    new=[r for r in rows if r['layout']=='new']
    idx={(r['site'],r['kind']):r for r in new}
    require(len(new)==len(idx)==131 and len(rows)==152,'count')
    cap={(r['site'],'plus' if r['from_side']=='右' else 'minus'):
         (int(r['lead_cap_ms']) if r['status']=='ok' else None) for r in read(
             HERE.parent/'sight/正式/候位.csv') if r['case']=='避让'}
    requests=[]
    for step in cfg['schedule']:
        s,k,side=step['site'],step['kind'],step['side']
        r=idx.get((s,k))
        if side!='clear':require(cap[s,side]==step['cap_ms'],'map disagreement')
        if r:
            require((r['side'],r['sensor'],int(r['lead_ms']))==(side,step['sensor'],step['applied_ms']),'lookup')
        else:require(step['decision']=='no_route','missing')
        requests.append(dict(step,started=int(bool(r and not step['repeat'])),device=0,
               trace=r['trace'] if r else None,actual_pass=int(r['accepted']) if r else None,
               fulfilled=int(step['decision']=='exact' and r['accepted']=='1')))
    require(len(requests)==184 and sum(r['started'] for r in requests)==len(idx),'coverage')
    save(out,'调度',requests)
    ordinary={r['site']:int(r['ordinary']) for r in read(OLD/'核验/路线.csv')}
    routes=[]
    sides=[]
    for site in run.SITES:
        trials=[r for r in new if r['site']==site and r['sensor']=='wide']
        conn=bool(cfg['closures'][site]['legs'])
        enough=all(cap[site,k]==2000 for k in SIDES)
        status=assess(True,conn,'wide',True,enough,complete(trials),ordinary[site]==7)
        routes.append(dict(site=site,connected=int(conn),ordinary=ordinary[site],cap_plus=cap[site,'plus'],
            cap_minus=cap[site,'minus'],device=0,reason=status,verdict='OFFLINE_ONLY' if status=='OFFLINE_ONLY' else 'REVIEW',
            **stats(trials)))
        for side in SIDES:
            data=[r for r in trials if r['side']==side]
            hits=[int(r['lead_ms']) for r in data if int(r['accepted'])]
            sides.append(dict(site=site,side=side,cap_ms=cap[site,side],connected=int(conn),
                hit_ms='|'.join(map(str,hits)) or None,**stats(data)))
    save(out,'路线',routes)
    save(out,'两侧',sides)
    target=[r for r in new if r['side']!='clear']
    groups=[]
    def add(tag,data):
        row=dict(tag=tag,**stats(data))
        groups.append(row)
        print(tag,*(row[k] for k in ('runs','accepted','overlap','stopped','timeouts','conflict','invalid','extras')))
    add('reference',[r for r in rows if r['layout']=='base' and r['side']!='clear'])
    add('empty',[r for r in new if r['side']=='clear'])
    add('stress',target)
    for mode in ('native','screen','wide'):
        far=[r for r in target if r['sensor']==mode and int(r['lead_ms'])==cap[r['site'],r['side']]]
        require(len(far)==14,'missing extreme')
        add(mode+'_max',far)
    for n in LAGS:add('wide_'+str(n),[r for r in target if r['sensor']=='wide' and int(r['lead_ms'])==n])
    save(out,'分组',groups)
    print(Counter(r['decision'] for r in requests))
    print(Counter(r['reason'] for r in routes))


if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
