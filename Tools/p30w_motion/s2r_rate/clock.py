"""30 Hz lab counterfactual using one-view B data, D stagger and V10 elapsed times."""
from functools import lru_cache
from s2r_camloop.boot_source import cameras
from s2r_linkbudget.trial import HERE as PREVIOUS,PREV as SUPPORT
from s2r_pairpath.window import original
from s2r_linkbudget.budget import delivered,expiry,CALL,MS,WARM,TTL
from s2r_unified.run import require,sha
from .flow import pipeline
from pathlib import Path
HERE=PREVIOUS.parents[1]/'task_p30w_s2r_rate/main'
PIN='68579a2656510323534b6aca84434053b4a9d2058ae4b341bd088df0787906c3'
PLAN='292aa629b0d17ef61220b6ef910a593a747313400f4516a21d694f0e6c990e11'
END=540_000*MS

@lru_cache(None)
def inputs():
    b=cameras('B')['video2',1]['frames'][6:,:3].tolist()
    p,svc=original()
    require(len(p)==len(svc)==5294 and len(b)==858 and [x[0] for x in b]==list(range(7,865)),'source length')
    return b,p.tolist(),svc.tolist()

@lru_cache(6)
def observations(step,transport):
    b,d,svc=inputs()
    rows=[]
    for k in range(30000):
        j,i=divmod(k*step,len(b)-1)
        a=k%len(d)
        num,F,R,Q,T,margin=d[a]
        dt=svc[a]
        tx=T-Q-dt if transport is None else transport*MS
        f=b[i][1]-b[0][1]+j*(b[-1][1]-b[0][1])+d[0][1]
        r=f+(R-F)
        dq=max(f+b[i][2]-b[i][1],r+b[i+1][2]-b[i+1][1])
        require(f<r<=dq and tx>0 and (k==0 or f>rows[-1][1] and r>rows[-1][2]),'stamp')
        rows.append((7+k,f,r,dq,margin,dq+tx,dt,num,b[i][0]))
        if r>END:break
    return rows

def model(step=1,transport=None,slots=3,tail_ms=4):
    src=observations(step,transport)
    out=pipeline(((v[5],v[6]) for v in src),slots,tail_ms*MS)
    prior=WARM
    for (seq,f,r,dq,m,rx,dt,d,b),(u,start,finish,commit) in zip(src,out,strict=True):
        tick=delivered(commit)
        yield dict(seq=seq,d_seq=d,b_seq=b,front=f,rear=r,dq=dq,margin=m,rx=rx,service=dt,lane=u,
            begin=start,finish=finish,commit=commit,use=tick,prior=prior,late=int(tick>expiry(prior)),
            margin_ns=prior+TTL-CALL-commit,wait=start-rx)
        prior=f-m

@lru_cache(None)
def schedule(tag):
    require(tag=='rx20','profile')
    data={}
    for a in model():
        t=delivered(a['rear'])//MS
        require(t not in data and t*MS-40*MS<=a['front']<a['rear']<=t*MS<a['dq']<=a['commit'],'cadence')
        data[t]=tuple(a[key] for key in ('seq','front','rear','dq','commit','margin'))
    return data
