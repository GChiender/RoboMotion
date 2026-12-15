"""Counterfactual evidence timing only. No flags, coordinates or commands are resimulated."""
import sys,csv,json
from pathlib import Path
import numpy as np
from .vision_clock import MS,check,replay,opening,slack
from .vision_inputs import SIZE,STAMPS,REC,audit,physical,jobs

def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def save(path,data):
    with path.open('x')as f:print(json.dumps(data,indent=2,ensure_ascii=False),file=f)

def quantile(a,p):return round(float(np.percentile(a,p)),6)

def contiguous(items):
    return [i for i in range(len(items)-SIZE+1) if all(len(x['keys'])==2 for x in items[i:i+SIZE])]

def blocks(valid):
    picked=[]
    for i in valid:
        if not picked or i>=picked[-1]+SIZE:picked.append(i)
    return picked

def window(name,turn,i,svc,guard):
    # The last nominal image (13.9 s) is not due to replace its predecessor until after the horizon.
    ingress=[s+36*MS for s in STAMPS]
    margins=slack(ingress,svc,STAMPS,guard)[:-1]
    first=next((k for k,x in enumerate(margins,1)if x<0),None)
    limit=36*MS+min(margins)
    # Independent computation as a Lindley recursion for waiting time at a 100 ms cadence.
    waiting=0
    limits=[]
    check(max(guard)<6*MS and min(guard)>=0 and min(svc)>20*MS,'clock range')
    for j,duration in enumerate(svc):
        if 0<j<SIZE-1:limits.append(144*MS-waiting-duration)
        waiting=max(0,waiting+duration-100*MS)
    check(min(limits)==limit,'queue margin')
    return dict(profile=name,turn=turn,start=i,finish=i+SIZE-1,ok=int(min(margins)>=0),
        worst_seq=int(np.argmin(margins))+1,first_late=first,first_fault_ms=first*100-460 if first else None,
        opening_slack_ns=min(margins[:34]),ingress_limit_ns=limit,extra_ns=min(margins),max_service_ns=max(svc))


def budgets(windows):
    rows=[]
    for name in sorted({w['profile'] for w in windows}):
        sub=[w for w in windows if w['profile']==name]
        for estimate in (0,20,27,28,30,36,40,60,80,100,125):
            rows.append(dict(profile=name,ingress_ms=estimate,windows=len(sub),
                on_time=sum(w['ingress_limit_ns']>=estimate*MS for w in sub),
                open_time=sum(w['opening_slack_ns']+36*MS>=estimate*MS for w in sub),
                minimum_ns=min(w['ingress_limit_ns']for w in sub),
                maximum_ns=max(w['ingress_limit_ns']for w in sub)))
    return rows


def profiles(d,tests):
    def vector(k):return [x[k] for x in d]
    guard=vector('guard')
    ingress=[s+36*MS for s in STAMPS]
    slower=[s+v for s,v in zip(STAMPS,vector('ingress'),strict=True)]
    def scale(pc,x):return (pc*x+99)//100
    def observed(pc):return [scale(pc,t) for t in vector('service')]
    def hints(pc):return [(scale(pc,x['first0']),scale(pc,x['first1']))for x in d]
    arms=[('sim',0,ingress,observed(80),hints(80)),
          ('no_hint',0,ingress,observed(80),None),
          ('D100',0,ingress,observed(100),hints(100)),
          ('D_rx',0,slower,observed(100),hints(100))]
    def service(sub):
        check(len(sub)==SIZE and all(len(r['keys'])==2 for r in sub),'need both images')
        return [round(r['ms']*MS)+k for r,k in zip(sub,vector('prep'),strict=True)]
    windows=[]
    def scan(name,turn,rows):
        for i in contiguous(rows):
            sub=rows[i:i+SIZE]
            windows.append(window(name,turn,i,service(sub),guard))
            windows.append(window(name+'_ideal',turn,i,[round(r['ms']*MS)for r in sub],guard))
    for name in ('alone','gpu','cpu'):
        for turn in range(3):
            sub=tests[name][turn*192:(turn+1)*192]
            scan(name,turn,sub)
            # The first 146 complete pairs of the benchmark round, including context.
            arms.append((name,turn,ingress,service(sub[:SIZE]),None))
        rows=tests[name]
        paired=rows[1:3]+[r for r in rows if r['target']]
        arms.append(('paired_'+name,0,ingress,service(paired),None))
    full=tests['cpu_full']
    valid=contiguous(full)
    for i in blocks(valid):
        svc=service(full[i:i+SIZE])
        arms.extend([('long',i,ingress,svc,None),('long_rx',i,slower,svc,None)])
    scan('long',0,full)
    return arms,windows,guard


def rollout(spec,guard,entry):
    name,i,arrival,service,hints=spec
    meta,cap,updates,old,home=entry
    flags=[tuple(pair)for pair in cap[:,4:6].tolist()]
    data,end,gaps=replay(arrival,service,STAMPS,guard,flags,hints)
    opened,review=opening(data,old,home)
    if name=='sim':
        check(np.array_equal(end,cap[:,3]),'ready')
        check(np.array_equal([r[:8]for r in data],updates),'updates')
        check(opened==3000 and review is None,'gate')
    rows=data[30:]
    check(len(rows)==700 and rows[-1][0]==13980,'horizon')
    fault=next((r for r in data if r[7]),None)
    missed=next((k for k,x in enumerate(gaps[:-1],1)if x<0),None)
    check((missed is None)==(fault is None),'deadline disagreement')
    if missed is not None:
        check((missed*100-460)==fault[0],'first expired callback')
    take=lambda p:next((r[0] for r in rows if p(r)),None)
    first=take(lambda r:r[9])
    valid=take(lambda r:r[9] and not r[7])
    when=float(meta['entry_ms']) if meta['entry_ms'] else None
    fresh=[v for v in rows if not v[7]]
    after=sum(not v[7] and v[6] for v in rows)
    age=[v[2] for v in rows]
    seed=dict(site=meta['site'],kind=meta['kind'],branch=meta['branch'],condition=meta['condition'],profile=name,block=i)
    item=dict(**seed,baseline_trace=meta['trace'],baseline_deny_ms=meta['deny_ms'],entry_ms=when,
        first_image_alarm_ms=first,first_before_fault_ms=valid,trigger_before_entry=int(valid<=when) if valid is not None and when is not None else 0,
        delay_to_entry_ms=when-valid if when is not None and valid is not None else None,
        rows=len(rows),before_fault=len(fresh),eligible_ticks=after,opened_ms=opened,review_ms=review,
        first_fault_ms=fault[0] if fault else None,cause=fault[8] if fault else None,p95_age_ms=quantile(age,95),
        worst_age_ms=max(age),min_slack_ns=min(gaps[:-1]),first_late=missed,overdue=sum(t<0 for t in gaps[:-1]),
        ordered_max_lag_ms=max(t-s for s,t in zip(STAMPS,end,strict=True))/MS,
        first_alert_serial=next((int(j)for j,v in enumerate(flags)if any(v)),None))
    return item,data,end,gaps


def summarize(items,arms):
    rows=[]
    for name in dict.fromkeys(a[0] for a in arms):
        sub=[v for v in items if v['profile']==name]
        ref=[r for r in sub if r['site']=='N411' and r['kind']=='avoid_matched']
        check(len(sub)==len(ref)*42,'groups')
        for branch in ('avoid','around'):
            bs=[r for r in sub if r['branch']==branch]
            delays=[r['delay_to_entry_ms'] for r in bs if r['delay_to_entry_ms'] is not None]
            rows.append(dict(profile=name,branch=branch,blocks=len(ref),jobs=len(bs),
                distinct_routes=len({(r['kind'],r['site']) for r in bs}),ticks=sum(r['rows']for r in bs),
                fresh=sum(r['before_fault']for r in bs),eligible=sum(r['eligible_ticks']for r in bs),
                opened=sum(r['opened_ms']==3000 for r in bs),continuous=sum(r['first_fault_ms'] is None for r in bs),
                crossing=sum(r['entry_ms'] is not None for r in bs),paired=len(delays),
                at_or_before=sum(r['trigger_before_entry']for r in bs),
                lead_ms_median=quantile(delays,50) if delays else None,
                worst_slack_ns=min(r['min_slack_ns'] for r in bs),
                p95_age_ms_max=max(r['p95_age_ms'] for r in bs)))
    return rows


def run(out):
    out.mkdir()
    score,tests=audit()
    d=physical()
    arms,windows,guard=profiles(d,tests)
    entries=list(jobs())
    save(out/'来源.json',REC)
    write(out/'服务.csv',d)
    write(out/'窗口.csv',windows)
    write(out/'预算.csv',budgets(windows))
    items=[];events=[];tapes=[]
    for spec in arms:
        name,i,rx,service,hints=spec
        for z,entry in enumerate(entries):
            item,data,done,gaps=rollout(spec,guard,entry)
            items.append(item)
            if z==0:
                print(name,i,item['opened_ms'],item['first_fault_ms'],item['min_slack_ns']/MS,item['p95_age_ms'],flush=True)
                for j in range(SIZE):
                    tapes.append(dict(profile=name,block=i,seq=j,stamp_ns=STAMPS[j],guard_ns=guard[j],
                        input_ns=rx[j],service_ns=service[j],done_ns=done[j],wait_ns=done[j]-rx[j]-service[j],
                        front_ns=done[j]-service[j]+hints[j][0] if hints else None,
                        rear_ns=done[j]-service[j]+hints[j][1] if hints else None,
                        slack_ns=gaps[j-1] if 0<j<SIZE-1 else None))
            if name in ('sim','D100','D_rx','no_hint') or i==0:
                for t,seq,age,n,new,tip,ok,bad,fault,alarm in data:
                    if t<0 or not (new or tip or t==item['first_fault_ms'] or t==0):continue
                    events.append(dict(site=item['site'],kind=item['kind'],profile=name,block=i,
                        t=t,seq=seq,age_ms=age,streak=n,new=new,tip=tip,ok=ok,fault=fault,alarm=alarm))
    write(out/'队列.csv',tapes)
    write(out/'决策.csv',items)
    write(out/'事件.csv',events)
    groups=summarize(items,arms)
    write(out/'分组.csv',groups)
    windows=[w for w in windows if w['profile']=='long']
    summary=dict(bench=dict(num_images=score['frames'],gt=score['gt'],predicted=score['pred'],correct=score['hit'],
            occupancy=score['near_hit'],occupied=score['occupied'],warnings=score['linked_warning']),
        runs=len(entries),profiles=len(arms),decision_rows=len(items),observed_ticks=len(items)*700,
        normal=42*730,nominal_pairs=42*146,windows=len(windows),clean=sum(w['ok'] for w in windows),
        worst_window_ns=min(w['extra_ns'] for w in windows),best_window_ns=max(w['extra_ns']for w in windows))
    print(summary)
    save(out/'复核.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]))