"""Compare two continuous inference tapes at identical global camera arrival times."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
from .score import batch,factors,episodes,pct,MS,TTL,CALL,SUSTAINED,observations
from .factor import read,save,sha,require,PREVIOUS,HERE

def compare_stage(r):
    f=r['rx_ns']+r['service_ns']
    requested=f+r['submit_lag_ns']
    deadline=r['deadline_ns']
    require(requested+r['wait_ns']==r['ready_ns']<=r['commit_ns'] and r['late']==int(r['commit_ns']>deadline),'unexplained')
    if f>deadline:return 'service'
    if requested>deadline:return 'submit'
    if r['ready_ns']>deadline:return 'queue'
    return 'publish' if r['late'] else 'ok'

def phase(prior,commit):
    return [i for i in range(20) if (commit-i*MS+CALL-1)//CALL*CALL+i*MS>prior+TTL]

def overlap_count(intervals):
    count=0
    last=None
    for a,b in sorted(intervals):
        require(b>a,'interval')
        if last is not None and a<last:count+=1
        last=b if last is None else max(b,last)
    return count

def clocks(raw,frames,pick):
    origin=[int(f[5]) for f in frames]
    due=[i*10**9//15 for i in range(-8,0)]+[t-origin[0] for t in origin]
    ids=[(4465+i)%5301 for i in range(len(due))]
    prev=PREVIOUS/'长测/长测.csv'
    require(sha(prev)==SUSTAINED,'changed prior')
    ref=[dict(r,origin='0',load='1',arm='overlap') for r in read(prev)]
    results=[]
    for name,arm,load,rows in [('baseline','overlap',1,ref),('fresh',pick,0,raw)]:
        r,t=batch(name,arm,load,rows,frames,ids,due,ref,True)
        r['overlaps']=overlap_count([(int(x['begin_ns']),int(x['finish_ns'])) for x in rows[8:]])
        results.append((r,t))
    require(results[0][0]['late']==4918 and results[0][0]['first_ms']==6380,'baseline timing')
    return results

def resource(run,resources):
    start=run['start'];end=run['end']
    r=[x for x in resources if start<=int(x['time_ns'])<=end]
    require(len(r)>10,'resource gap')
    def diff(k):return int(r[-1][k])-int(r[0][k])
    stats={k:round(float(np.mean([float(v[k]) for v in r])),3) for k in ['temp','gpu','mhz','watts']}
    return dict(samples=len(r),cpu=round(100*(1-diff('idle')/diff('cpu')),3),**stats)

def inspect(src):
    meta=json.loads((src/'环境.json').read_text())
    original=json.loads((PREVIOUS.parent/'overlap/正式/启动.json').read_text())
    require(meta['manifest']==original['manifest'] and len(meta['models'])==2,'source')
    for m,n in zip(meta['models'],original['units'],strict=True):
        require(all(m[k]==n[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')),'model')
        for k in ('main','aux'):
            require(all(m[k][c]==n[k][c] for c in ('fused','before','after')),'GPU path')
    for name,pin in meta['code'].items():
        require(sha(Path(__file__).with_name(name+'.py'))==pin,'code')
    summary,ticks=factors(src)
    require(json.loads((src/'选择.json').read_text())==summary,'preselection')
    rows=read(src/'资源.csv')
    for n,r in enumerate(summary['observations'],1):
        b=read(src/('实验%d.csv'%n))[8:]
        r['overlaps']=overlap_count([(int(x['begin_ns']),int(x['finish_ns'])) for x in b])
        r.update(resource(r,rows))
    long=clocks(read(src/'整场.csv'),observations(2,None),summary['arm'])
    long[1][0].update(resource(long[1][0],rows))
    return summary,ticks,long

def run(src,dest):
    summary,ticks,comparison=inspect(src)
    pieces=[];all_pairs=[];ph=[];stalls=[];stats=[]
    for run,events in comparison:
        for event in events:
            event['cause']=compare_stage(event)
            event['phases_late']=len(phase(event['previous_ns'],event['commit_ns']))
        for i in range(20):
            lost=[e for e in events if i in phase(e['previous_ns'],e['commit_ns'])]
            ph.append(dict(source=run['name'],phase=i,late=len(lost),first_seq=lost[0]['seq'] if lost else None))
            if not i:require(len(lost)==run['late'],'control check')
        segments=episodes(events)
        stalls.extend(dict(source=run['name'],**z) for z in segments)
        result=dict(run)
        result.update({k:run.get(k) for k in ['samples','cpu','temp','gpu','mhz','watts']})
        result['longest']=max((x['count'] for x in segments),default=0)
        stats.append(result)
        for start in range(0,len(events),576):
            b=events[start:start+576]
            counts=Counter(r['cause'] for r in b)
            pieces.append(dict(source=run['name'],start=b[0]['seq'],end=b[-1]['seq'],count=len(b),late=sum(x['late'] for x in b),
                service=counts['service'],submit=counts['submit'],queue=counts['queue'],publish=counts['publish'],
                wait95_ms=pct([x['wait_ns']/MS for x in b],95),compute95_ms=pct([x['service_ns']/MS for x in b],95),
                latency95_ms=pct([x['latency_ns']/MS for x in b],95)))
        all_pairs.extend(events)
    require(all(a['measure_seq']==b['measure_seq'] and a['rx_ns']==b['rx_ns'] for a,b in
                zip(comparison[0][1],comparison[1][1],strict=True)),'not comparable')
    dest.mkdir()
    for label,body in [('对照',summary['observations']),('短窗',ticks),('长测',stats),('分段',pieces),('交接',all_pairs),('相位',ph),('超期',stalls)]:
        save(dest/(label+'.csv'),body)
    print(stats,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
