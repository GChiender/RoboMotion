"""Offline agitation and queue checks. All queue results are non-authorizing."""
import csv,json,sys
from pathlib import Path
import numpy as np
from unittest.mock import patch
from s2r_unified import dispatch
from .trial import HERE,PROFILES,run
from .score import save,sha,require,end

TAGS=(*PROFILES,'drive')
def still(flags,n):
    quiet=0
    for i,x in enumerate(flags):
        quiet=0 if x else quiet+1
        if quiet==n:return (i+1)*20,int(any(flags[i+1:]))
    return None,0

def read(f):
    with f.open(encoding='utf-8-sig') as fd:return list(csv.DictReader(fd))

def folder(base,s,k):
    return (base/'前进/试验/pauseC' if k=='drive' else base/'试验'/k)/'4/ok'/s

def settling(base):
    rows=[]
    for r in read(base/'核验/前进.csv'):
        s=r['site']
        b=folder(base,s,'drive')
        i=int(r['fault_ms'])//20
        h,=b.rglob('hold.npz')
        with np.load(h) as data:
            speed,spin=[data[key][160+i:] for key in ('peak_xy','peak_spin')]
        flags=(speed>.01)|(spin>.05)
        require(end(flags)==int(r['quiet_ms']),'unstable tail')
        f=b/r['source']
        require(sha(f)==r['trace'],'plant checksum')
        with np.load(f) as z:
            p=z['plant'][i-1:,:2]
        require(len(p)==len(flags)+1,'observation length')
        row=dict(site=s,after_ms=len(flags)*20,last_excess_end_ms=end(flags),post_1s_speed_max=float(max(speed[50:])),
            post_1s_spin_max=float(max(spin[50:])),hold_sha=sha(h))
        for n in (25,50,100):
            first,later=still(flags,n)
            row['quiet_'+str(20*n)]=first
            row['later_'+str(20*n)]=later
            row['drift_'+str(20*n)]=float(1000*max(np.linalg.norm(p[first//20:]-p[first//20],axis=1))) if first else None
        rows.append(row)
    return rows

def queue(k,sites=None,base=HERE):
    require(k in TAGS,'unknown intervention')
    approved=dispatch.plan()[1]
    if sites is None:sites=approved
    require(all(s in approved for s in sites),'pending review from prior test')
    table=base/'核验'/('前进.csv' if k=='drive' else '复核.csv')
    rows=read(table)
    def fetch(s):
        r,=[r for r in rows if r['site']==s and r['profile']==k]
        b=folder(base,s,k)
        f=b/r['source']
        require(f.resolve().is_relative_to(b.resolve()) and f.name=='trace.npz' and sha(f)==r['trace']
                and sha(next(b.rglob(s+'-rgb.npz')))==r['rgb']
                and sha(b/'单穿/unified.npz')==r['monitor'] and sha(b/'单穿/camera.npz')==r['camera'],'source')
        doc=json.loads(f.with_name('review.json').read_text())
        require(not doc['checks'] and doc['fault']==r['reason'] and
            doc['fault']=={'imuGap':'board_imu','mitGap':'board_target','rxGap':'rx_imu','drive':'board_imu'}[k],'receipt')
        return dict(site=s,device=False,qualified=0,completed=0,panels=0,approved=0,provider=r['mode'],
            terminal=doc['fault'],trace=sha(f),restarts=len(doc['restarts']),fault_ms=int(r['fault_ms']))
    with patch.object(dispatch,'PROFILES',TAGS):
        out=dispatch.evaluate(k,sites,fetch)
    return dict(out,evidence_replay=True,held_by_prior=[s for s in run.SITES if s not in approved])

def output(base,dest):
    dest.mkdir()
    save(dest,'停稳',settling(base))
    for k in TAGS:
        result=queue(k,base=base)
        require('error' not in result and result['state']=='REVIEW' and len(result['pending'])==27 and
                len(result['results'])==1 and not result['authorized'],'later task')
        with (dest/(k+'.json')).open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
if __name__=='__main__':
    if sys.argv[1]=='build':output(*map(Path,sys.argv[2:]))
    else:
        r=queue(sys.argv[1],sys.argv[2:] or None)
        print(json.dumps(r,indent=2,ensure_ascii=False))
        sys.exit(2 if 'error' in r else 3)
