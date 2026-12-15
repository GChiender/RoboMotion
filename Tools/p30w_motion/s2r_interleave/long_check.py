"""Verify sustained queue ordering separately from the short-loop simulations."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_camloop.report import save
from .clock import HERE,CSV,read,require,sha,observations,MS,project
from .stress import sequence

def episodes(rows):
    out=[]
    for r in rows:
        if not r['late']:continue
        if not out or r['seq']!=out[-1]['end']+1:
            out.append(dict(start=r['seq'],end=r['seq'],count=0,first_ms=r['deadline_ns']//MS,worst_ns=0))
        a=out[-1]
        a.update(end=r['seq'],count=a['count']+1,worst_ns=max(a['worst_ns'],-r['slack_ns']))
    return out

def admit(plan,cert):
    if plan['state']!='PROPOSED':return plan.copy()
    if (cert['verified'] is True and plan['profile']==cert['arm']=='overlap15' and cert['count']==8074
            and cert['late']==0 and cert['different']==0):
        return dict(plan,gate='sustained_simulation_only')
    return dict(plan,state='REVIEW',order=[],deferred=plan['order']+plan['deferred'],gate='sustained_failed')

def compute(root):
    from .pins import TABLE
    raw=root/'长测/长测.csv'
    data=read(raw)
    ids=sequence(5301,8074)
    frames=observations(2,None)
    rx=[t[5] for t in frames]
    require(sha(CSV)==TABLE,'reference hash')
    short=[r for r in read(CSV) if r['arm']=='overlap15']
    due=json.loads((raw.parent/'arrival.json').read_text())
    require(len(data)==len(ids)==len(due) and len(short)==584 and [r-rx[0] for r in rx]==due[8:],'coverage')
    last=-10**10
    differs=0
    for i,(b,expected) in enumerate(zip(data,ids,strict=True)):
        sub,start,feat,post,done=(int(b[k]) for k in ('submit_ns','begin_ns','feature_ns','post_ns','finish_ns'))
        require(b['arm']=='stress15' and int(b['warm'])==int(i<8) and int(b['index'])==i-8
            and int(b['seq'])==expected and int(b['order'])==i and int(b['due_ns'])==due[i]
            and due[i]<=sub<=start<=feat<=post<=done and post>=last and done>last
            and int(b['wait_ns'])==start-sub and int(b['service_ns'])==done-start
            and int(b['due_latency_ns'])==done-due[i],'timeline')
        if i<len(short):
            differs+=int(any(b[k]!=short[i][k] for k in ('terminal0','terminal2','detail0','detail2')))
        last=done
    samples=data[8:]
    ticks=list(project(frames,[int(r['due_latency_ns']) for r in samples]))
    for r,b in zip(ticks,samples,strict=True):
        r['measure_seq']=int(b['seq'])
        r['cycle']=(r['seq']-7+4473)//5301
        for col in ['service_ns','wait_ns','slot','crops']:
            r[col]=int(b[col])
        r['submit_lag_ns']=int(b['submit_ns'])-int(b['due_ns'])
    parts=episodes(ticks)
    late=[r for r in ticks if r['late']]
    def numbers(key):
        a=np.array([r[key] for r in ticks])/MS
        return {key[:-3]+'_ms':[round(float(v),5) for v in np.percentile(a,[50,95,99,100])]}
    report=dict(verified=True,arm='overlap15',different=differs,count=len(samples),sha256=sha(raw),
                unique=len(set(ids[8:])),late=len(late),bursts=len(parts),first=late[0] if late else None,
                max_consecutive=max((p['count'] for p in parts),default=0),early=sum(r['late'] for r in ticks[:576]),
                slots=[sum(r['slot']==i for r in ticks) for i in range(2)],
                elapsed_ns=int(samples[-1]['finish_ns']),throughput=round(len(samples)*1e9/int(samples[-1]['finish_ns']),4),
                **numbers('latency_ns'),**numbers('wait_ns'),**numbers('service_ns'),**numbers('submit_lag_ns'))
    return report,ticks,parts

def verify():
    from .pins import SUSTAINED
    report,_,_=compute(HERE)
    require(report['sha256']==SUSTAINED and report==json.loads((HERE/'长测/结论.json').read_text()),'long test changed')
    return report

def output(dest):
    report,rows,parts=compute(HERE)
    if parts:save(dest,'超期',parts)
    save(dest,'交接',rows)
    with (dest/'结论.json').open('x') as f:json.dump(report,f,indent=2)
    print(report)
if __name__=='__main__':output(Path(sys.argv[1]))
