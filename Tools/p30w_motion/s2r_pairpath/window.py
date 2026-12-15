"""Use preserved arrival-to-decision times, never the V10 decision itself, in simulated time."""
from functools import lru_cache
from unittest.mock import patch
import sys
from pathlib import Path
import numpy as np
from s2r_camloop import audit
from s2r_recovery.simulate import CAM,route
from .stages import HERE,BASE,MS,delivery
PROFILES=('rx20','rx20p14','zeroDQ')
SIX=('V701','V702','V704','V709','V718','V730')
IDS=tuple('V'+str(i) for i in range(701,733))

def maximum(prev,stamp,margin,svc):
    if stamp<=prev or margin<0 or svc<0:raise ValueError('clock order')
    return 230*MS-(stamp-prev)-margin-svc

@lru_cache(None)
def original():
    p=audit.sequence('native')
    data=route.original(CAM)[7:]
    svc=np.array([r['ready_ns']-r['received_ns'] for r in data])
    if len(data)!=len(p) or (p[:,4]-svc<p[:,3]).any():raise ValueError('inconsistent host clock')
    return p,svc

@lru_cache(None)
def profile(tag):
    if tag not in PROFILES:raise ValueError('unknown treatment')
    p,svc=original()
    q=p.copy()
    rx=p[:,4]-svc
    q[:,3]=p[:,2]+(rx-p[:,3]) if tag=='zeroDQ' else p[:,1]+20*MS
    q[:,4]=q[:,3]+svc
    if tag=='rx20p14':q[:,1:5]+=14*MS
    if not np.all((q[:,1]<=q[:,2])&(q[:,2]<=q[:,3])&(q[:,3]<q[:,4])) or np.any(np.diff(q[:,4])<=0):
        raise ValueError('noncausal')
    return q

def expired(p):
    return audit.overruns(p)>250*MS

def timeline(tag):
    clock={}
    for row in profile(tag).tolist():
        t=delivery(row[2])//MS
        if t in clock or not t*MS-40*MS<=row[1]<row[2]<=t*MS<row[4]:
            raise ValueError('noncausal render')
        clock[t]=tuple(row)
    return clock

def jobs():
    return [(tag,s) for s in IDS for tag in PROFILES if tag!='zeroDQ' or s in SIX]

def pins():
    return dict(source=audit.sha(Path(__file__)),plan=audit.sha(HERE/'clock.md'),parent=BASE,field4='hypothetical_complete_rx_ns')

def single(root,pr,site):
    from s2r_camloop import run
    if (pr,site) not in jobs() or audit.sha(run.HERE.parent/'SHA256SUMS')!=BASE:raise ValueError('unregistered')
    original=run.depth.design
    def design(s):
        d,*other=original(s)
        d['pairpath']=pins()
        return d,*other
    with patch.object(run,'timeline',timeline),patch.object(run.depth,'design',design):
        run.run(root,pr,site)
if __name__=='__main__':single(Path(sys.argv[1]).resolve(),*sys.argv[2:])
