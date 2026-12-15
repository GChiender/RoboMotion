"""Offline D handover replay with measured, conditional and bounded alternatives."""
from pathlib import Path
import sys
import numpy as np
from s2r_pairpath.window import original,profile
from s2r_unified.audit import save,require
from .budget import WARM,MS,TTL,CALL,capacity,delivered,expiry,stages
from .phase import coverage
from .trial import schedule

MODES=('native','instant','onlyDQ','onlyLink','onlyHost','dqLink','dqHost','linkHost','proposal','prior20')
def model(tag,p,service):
    last=-10**12
    prior=WARM
    rows=[]
    for idx,((seq,f,r,dq,ready,margin),cost) in enumerate(zip(p.tolist(),service.tolist(),strict=True)):
        observed_tx=ready-dq-cost
        d=r+45*MS if tag in ('onlyDQ','dqLink','dqHost','proposal') else dq
        tx=20*MS if tag in ('onlyLink','dqLink','linkHost','proposal') else observed_tx
        work=50*MS if tag in ('onlyHost','dqHost','linkHost','proposal') else cost
        if tag=='native':
            arrival=begin=ready-cost
            end=ready
        elif tag=='instant':
            arrival=begin=end=ready-cost
            work=0
        elif tag=='prior20':
            d=None;tx=None;arrival=begin=f+20*MS;end=arrival+cost
        else:
            if tag not in MODES:raise ValueError('mode')
            arrival,begin,end=stages(d,tx,work,last)
        deadline=prior+TTL
        use=delivered(end)
        require((d is None or r<=d<=arrival) and arrival<=begin<=end and last<end and
                int(deadline//CALL*CALL)==expiry(prior),'invalid pipeline')
        rows.append(dict(mode=tag,seq=seq,front=f,rear=r,dq=d,tx=tx,rx=arrival,work=work,wait=begin-arrival,
            end=end,tick=use,prior=prior,deadline=deadline,margin=margin,slack=deadline-use,
            min_slack=capacity(prior,end,0),miss=int(use>deadline)))
        last=end
        prior=f-margin
    return rows

def metrics(tag,rows):
    first,*following=rows
    spans=coverage([(x['end'],x['deadline']) for x in following])
    bad=[x for x in following if x['miss']]
    late=next((x for x in rows if x['miss']),None)
    worst=min(following,key=lambda x:x['min_slack'])
    require(sum(b-a for a,b,n in spans)==CALL and spans[0][2]==len(bad),'coverage')
    cuts=[dict(mode=tag,start_ns=a,end_ns=b,errors=n) for a,b,n in spans]
    return dict(mode=tag,open_tick=first['tick'],open_ok=1-first['miss'],first_timeout=expiry(late['prior']) if late else None,
        first_missed=late['seq'] if late else None,bad=len(bad),n=len(following),
        queued=sum(x['wait']>0 for x in rows),max_wait=max(x['wait'] for x in rows),
        min_errors=min(n for a,b,n in spans),max_errors=max(n for a,b,n in spans),
        clean_ns=sum(b-a for a,b,n in spans if not n),worst=worst['seq'],min_slack=worst['min_slack'],
        zero_phase_slack=min(x['slack'] for x in following)),cuts

def run(dest):
    p,t=original()
    require(len(p)==5294 and len(t)==5294 and p[0,0]==7 and p[-1,0]==5300 and np.all(np.diff(p[:,0])==1),'D pair count')
    rows=[];groups=[];cuts=[]
    for k in MODES:
        item=model(k,p,t)
        if k=='proposal':
            np.testing.assert_array_equal(np.array([[r[a] for a in ('seq','front','rear','dq','end','margin')] for r in item]),
                np.asarray(list(schedule('rx20').values())))
        if k=='prior20':
            np.testing.assert_array_equal([r['end'] for r in item],profile('rx20')[:,4])
        summary,segs=metrics(k,item)
        print(k,summary['open_tick']//MS,summary['first_timeout'],summary['bad'],summary['clean_ns'],summary['min_slack'])
        rows.extend(item);groups.append(summary);cuts.extend(segs)
    table=[]
    for j in range(1,len(p)):
        idx,f,r,dq,ready,margin=map(int,p[j])
        prev=int(p[j-1,1]-p[j-1,5])
        table.append(dict(seq=idx,prev=prev,front=f,rear=r,late_dq=dq,rx=ready-int(t[j]),decision=ready,
            after_dq=capacity(prev,dq,0),after_rear=capacity(prev,r,0),work_after_rx=capacity(prev,ready-int(t[j]),0),
            work_if_dq45_tx20=capacity(prev,r+65*MS,0),deadline=prev+TTL))
    dest.mkdir()
    for key,data in [('阶段',rows),('汇总',groups),('相位',cuts),('预算',table)]:
        save(dest,key,data)
if __name__=='__main__':run(Path(sys.argv[1]))
