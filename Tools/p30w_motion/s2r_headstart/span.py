"""Duration audit only. No clock wrapping, no scene concatenation, no dispatch."""
from pathlib import Path
import sys
from .source import HERE,read,require,save

def cover(order,durations,expiry):
    if (type(expiry)!=int or expiry<=0 or len(order)!=len(set(order)) or
        any(type(durations.get(x))!=int or durations[x]<=0 for x in order)):
        raise ValueError('invalid duration list')
    total=sum(durations[x] for x in order)
    used=0
    for i,x in enumerate(order):
        if used+durations[x]>=expiry:
            return total,i,x,expiry-used
        used+=durations[x]
    return total,len(order),'',None

def spans(root):
    maps=read(root/'评估ahead/执行.csv')
    durations={r['site']:int(r['end_ms']) for r in maps if r['qualified']=='1'}
    require(len(durations)==len(maps)==32,'missing routes')
    one,=[r for r in read(root/'处理/长测.csv') if r['name']=='new']
    expiry=int(one['first_ms'])
    require(int(one['late'])>0 and all(int(r['expected_ms'])==expiry for r in maps),'clock mismatch')
    budgets=read(root/'调度/排班.csv')
    require([int(x['minutes']) for x in budgets]==list(range(1,301)),'budgets')
    rows=[]
    for r in budgets:
        order=r['sites'].split(',') if r['sites'] else []
        total,count,at,ms=cover(order,durations,expiry)
        require(len(order)==int(r['jobs']) and r['ready']=='0','preview only')
        rows.append(dict(minutes=r['minutes'],sites=len(order),reserved_ms=int(r['estimated'])*60000,
               route_ms=total,over_budget=int(total>int(r['minutes'])*60000),expiry_ms=expiry,
               before_expiry=count,intersects=at,offset_ms=ms,minimum_extra_ms=max(0,total-expiry+1)))
    return rows

if __name__=='__main__':
    items=spans(HERE)
    if len(sys.argv)>1:save(Path(sys.argv[1]),items)
    else:
        check=read(HERE/'预算核对.csv')
        require([{k:str(v) if v is not None else '' for k,v in r.items()} for r in items]==check,'changed')
    print(items[59],items[-1],sum(bool(r['intersects']) for r in items),sum(r['over_budget'] for r in items))
