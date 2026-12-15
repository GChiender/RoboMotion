"""Use the longer measured elapsed time for each image pair, never its detection."""
import sys
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch
from s2r_unified import run
from s2r_gapstudy.review import read
from . import capture
from .clock import HERE,sha,observations,pipeline,delivered,expiry,MS,require,WARM

DIGEST='ebf25468a6eb452528bb67461e348af49c6bdfc3e9f273f43e2fa16d1a4f9f8d'
@lru_cache(None)
def measurements(folder):
    path=folder/'逐对.csv'
    require(sha(path)==DIGEST,'timing version')
    data=read(path)
    result={}
    for name in ('splitA1','splitB1','splitB2','splitA2'):
        block=[r for r in data if r['arm']==name and r['warm']=='0']
        require([int(r['seq']) for r in block]==list(range(4473,5049)),'elapsed order')
        result[name]=[int(r['service_ns']) for r in block]
    result['slower']=[max(x,y) for x,y in zip(result['splitB1'],result['splitB2'],strict=True)]
    return result
def stream(durations,slots=2,link=None,step=2,tail=4):
    inputs=observations(step,link)
    work=[durations[i%len(durations)] for i in range(len(inputs))]
    out=pipeline(((a[5],c) for a,c in zip(inputs,work,strict=True)),slots,tail*MS)
    prior=WARM
    for i,((seq,f,r,dq,m,rx,_,d,b),(u,start,finish,commit)) in enumerate(zip(inputs,out,strict=True)):
        tick=delivered(commit)
        yield dict(seq=seq,d_seq=d,b_seq=b,front=f,rear=r,dq=dq,margin=m,rx=rx,service=work[i],lane=u,
            begin=start,finish=finish,commit=commit,use=tick,prior=prior,late=int(tick>expiry(prior)),
            margin_ns=prior+230*MS-commit,wait=start-rx,elapsed_seq=4473+i%len(durations))
        prior=f-m
@lru_cache(None)
def timeline(tag):
    require(tag=='rx20','profile')
    data={}
    for a in stream(measurements(HERE.parent/'gpu/正式')['slower']):
        t=delivered(a['rear'])//MS
        require(t not in data and t*MS-40*MS<=a['front']<a['rear']<=t*MS<a['dq']<=a['commit'] and not a['late'],'cadence')
        data[t]=tuple(a[key] for key in ('seq','front','rear','dq','commit','margin'))
    return data
@contextmanager
def register(s,k):
    with capture.register(s,k):
        origin=run.registration
        def pin():
            rec=origin()
            rec['rate'].update(concurrency=2,treatment='v10',timing=DIGEST,
                rate_plan=sha(HERE/'v10.md'),source=sha(Path(__file__)))
            return rec
        with patch.object(run,'registration',pin),patch.object(run.window,'timeline',timeline):
            yield
if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with register(s,k):capture.execute(Path(root),s,k)
