"""Derive results from the decoded tables. No task receives a scheduling credit for stations alone."""
from collections import Counter
from .audit import HERE,load,sha,one,require,model
from .queue import decide,choose
from .view import read
import json,sys

def summarize(a=HERE):
    allrows=read(a/'评估/场景.csv')
    current={r['site']:r for r in allrows if r['arm']=='normal'}
    old={r['site']:r for r in read(a/'旧版/场景.csv') if r['arm']=='normal'}
    tasks=read(a/'评估/工单.csv')
    q=read(a/'自动/预算.csv')
    require(len(q)==len(current)==len(old)==32 and all(r['complete']=='1' and not r['move_ms'] for r in old.values()),'prior')
    for c in q:
        site=c['site'];r=current[site]
        require(r['first_ms']==old[site]['first_ms'] and c['route']==r['route'] and
            r['old_reason']==old[site]['reason'] and int(r['move_ms'])>=int(r['first_ms'])+3000
            and r['changed_ms']==r['move_ms'] and r['axes']=='16' and r['boundary']=='201','paired '+site)
    s=load(a/'自动/调度.json')
    auto=model(a/'自动/normal'/s['request']['site'],a/'物理')
    chosen=current[auto['site']]
    require(auto==s['actual'] and auto['complete']==2 and auto['trace']==chosen['trace'] and s['request']['eligible']==1
          and q[0]['site']==auto['site'] and auto['end_ms']==int(chosen['end_ms']) and auto['route']==chosen['route'],'automatic repeat')
    def status(row):return 'complete' if row['complete']=='2' else row['reason']
    def stats(rows):
        misses=[r for r in rows if r['complete']!='2']
        finished=[r for r in rows if r['complete']=='2']
        returns=[t for t in tasks if t['arm']=='normal' and t['site'] in {r['site'] for r in rows} and t['complete']=='1']
        return dict(layouts=len(rows),families=len({r['family'] for r in rows}),outcomes=Counter(map(status,rows)),
             both=len(finished),confirmed=sum(int(r['stations']) for r in rows),
             completed_jobs=len(returns),posted=sum(int(r['captures']) for r in rows),
             worst_mm=max(float(j['endpoint_mm']) for j in returns),worst_deg=max(abs(float(j['endpoint_deg'])) for j in returns),
             shortest_ms=min(int(r['end_ms']) for r in finished),longest_ms=max(int(r['end_ms']) for r in finished),
             sites=[r['site'] for r in finished],pending=[r['site'] for r in misses],
             stops={k:max(float(r[k]) for r in misses) if misses else None for k in ('quiet_ms','zero_ms','travel_mm')})
    rows=list(current.values())
    candidates=[r for r in rows if r['control']=='0']
    budgets=[r for r in q if r['eligible']=='1']
    missed=[r['site'] for r in q if r['eligible']=='0' and r['control']=='0' and current[r['site']]['complete']=='2']
    false=[r['site'] for r in budgets if current[r['site']]['complete']!='2']
    return dict(single_delta_ms={x['site']:int(current[x['site']]['first_ms'])-int(x['ms']) for x in q if x['ms']!=current[x['site']]['first_ms']},offline=True,hardware=False,network=False,legacy=Counter(map(status,old.values())),
      all=stats(rows),pool=stats(candidates),budgeted=len(budgets),overrun=false,missed=missed,
      replay_candidates=[r['site'] for r in rows if decide(r,10)],
      recommended=choose(rows,10)['site'],auto=auto['site'],auto_expected=s['request']['forecast_ms'],auto_ms=auto['end_ms'],
      auto_trace=auto['trace'],moves=Counter(str(int(r['move_ms'])-int(r['first_ms'])) for r in rows),
      jobs=len(tasks),axes=len(read(a/'评估/逐轴.csv')),stress={r['arm']:r['reason'] for r in allrows if r['arm']!='normal'})

def lock(a):
    src=['评估/场景.csv','评估/工单.csv','评估/站点.csv','评估/逐轴.csv','自动/预算.csv','自动/调度.json','对照摘要.json']
    return {k:sha(a/k) for k in src}

def save():
    row=summarize()
    for n,v in [('对照摘要.json',row),('排班依据.json',None)]:
        with (HERE/n).open('x') as f:json.dump(v or lock(HERE),f,ensure_ascii=False,indent=2)
    print(json.dumps(row,ensure_ascii=False))
if __name__=='__main__':save()
