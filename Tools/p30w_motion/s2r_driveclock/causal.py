"""Post-hoc falsification only. Never replace an early crossing by a later one."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import json,sys
from .metrics import output,real,require
from .calibrate import pick,GRID,FIT

def order(start,event,lag,value):
    if start>=event or lag not in GRID:raise ValueError('invalid execution clock')
    apply=(start-event)%500_000+round(lag*1_000_000)
    if value is None:return apply,'missing'
    t=round(value*1_000_000)
    return apply,'early' if t<apply else 'equal' if t==apply else 'after'

def summary(key,d,rows):
    measured=[r for r in rows if r['real_ms']]
    counts=Counter(r['timing'] for r in rows)
    return dict(clip=key,lag=d,events=len(rows),observed=len(measured),
        **{k:counts[k] for k in ('early','equal','after','missing')},
        cost=mean(abs(float(r['error'])) if r['timing']=='after' else 16 for r in measured),
        paired=sum(r['timing']=='after' for r in measured),
        within=sum(r['timing']=='after' and r['screen']=='within' for r in measured))

def review(src,dest):
    anchors={r['key']:int(r['start']) for r in real.load_rows(src/'迁移/预测.csv')}
    raw=real.load_rows(src/'迁移/逐次.csv')
    groups=defaultdict(list)
    for r in raw:
        k=r['clip']
        when=int(r['event_ns'])
        anchor=anchors['D1' if k.startswith('D') else k]
        d=float(r['lag'])
        sent,tag=order(anchor,when,d,float(r['sim_ms']) if r['sim_ms'] else None)
        r.update(timing=tag,execution_ns=sent)
        for g in [k]+(['D'] if k.startswith('D') else []):
            groups[g,d].append(r)
    rows=[summary(k,d,parts) for (k,d),parts in groups.items()]
    alt=pick([v for v in rows if v['clip'] in FIT])
    check=real.load_rows(src/'验证/阶跃.csv')
    stats={}
    for label,d in [('base',0),('delay',5.5)]:
        count=Counter()
        for row in check:
            def value(s):
                entry=row[label+'_'+s]
                return float(entry) if entry else None
            args=(anchors[row['clip']],int(row['event_ns']),d)
            when,result=order(*args,value('ms'))
            require(when==round(value('execution_ms')*1_000_000),'command tick')
            count[result]+=1
            if order(*args,value('confirm'))[1]=='early':count['confirm_early']+=1
            if all(row[x+'_ms'] for x in ('real','base','delay')) and row[label+'_screen']=='within':
                count['within_'+result]+=1
        stats[label]=dict(count)
    dest.mkdir(exist_ok=False)
    output(dest,'时序复核',rows)
    output(dest,'逐项复核',raw)
    data=dict(hypothesis_only=True,original_selection_ms=2,posthoc_cost_minimum_ms=alt,clock=stats,
              means=[dict(lag=d,cost=mean(v['cost'] for v in rows if v['clip'] in FIT and v['lag']==d)) for d in GRID])
    (dest/'复核摘要.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(stats,alt)
if __name__=='__main__':review(*map(Path,sys.argv[1:]))
