"""Counterexamples on old prefixes. Scores are not credited to a closed loop."""
from pathlib import Path
from collections import Counter
import sys,math
import numpy as np
from . import guard,fixture,window,trials
from .audit import require,read,load,sha,csv_out

def shadow(base):
    rows=[]
    for cohort,tree in [('视场','视场'),('新图','新图/lens')]:
        runs={a['site']:a for a in read(base/(cohort+'复核')/'任务.csv') if a.get('method','lens')=='lens'}
        reset={a['site']:a for a in read(base/(cohort+'复核')/'恢复.csv') if a.get('method','lens')=='lens'}
        for key,r in sorted(runs.items()):
            p=base/tree/'45/normal'/r['source']
            trace=p/load(p/'result.json')['name']/'trace.npz'
            require(sha(trace)==r['trace'],'old normal')
            with np.load(trace) as z:ob=z['observations']
            times=np.flatnonzero((ob[:-1,7]==1)&(ob[:-1,8]>=0)&(ob[1:,0]-ob[:-1,8]>=2000))+1
            times=times[times*20<=int(reset[key]['ms'])] if key in reset else times
            if key in reset:require(len(times)>0,'no gate')
            for d in [2,3,4,5,6]:
                when=None
                for i in times:
                    points={(round(float(x),d),round(float(y),d)) for x,y in ob[i-100:i+1,2:4]}
                    if len(points)==1:
                        when=int(i*20)
                        break
                rows.append(dict(site=key,digits=d,precision_mm=10.**(3-d),prior=int(r['strict']),
                    release=int(reset[key]['ms']) if key in reset else None,checks=len(times),first_veto=when,
                    blocked=int(when is not None),source=r['trace']))
    require(len(rows)==400,'coverage')
    return rows

def jitter(src):
    out=[]
    home=src/'冻结'
    for row in load(home/'运行.json'):
        if row['method'] not in ('restamp','cofreeze'):continue
        r=row['entry']['row']
        p=home/row['method']/'45/common'/r['folder']
        with np.load(p/load(p/'result.json')['name']/'trace.npz') as z, np.load(p/'witness.npz') as w:
            loc,eyes,points=w['local'],w['reference'],w['corners']
            xy=z['observations'][:,2:4]
            end=load(home/'legacy'/(r['site']+'_'+r['model']+'.json'))['entry']['row']['release']
            baseline=home/'legacy'/'45/common'/r['folder']
            with np.load(baseline/load(baseline/'result.json')['name']/'trace.npz') as old:
                schedule=old['observations'][:,7:9]
            if r['release'] is not None:require(end==r['release'],'restart')
            t0=r['onset']
            # Time is a fixed old deadline for reporting. No generator can read it.
            for amp in [0.,.2]:
                gate=guard.Gate(w['center'])
                veto=window.Pending(4)
                n=0
                first=other=None
                for a in loc:
                    t=int(a[0])
                    if t>end:break
                    hdr=fixture.decode(a[1:7],'odometer',a[7:].tolist())
                    if t>=0:
                        x,y=xy[t//20]
                        if t>=t0:x=round(float(x)+amp/1000*math.sin(2*math.pi*(t-t0)/2000),6)
                        hdr['data']=[round(float(x),3),round(float(y),3)]
                        blocked,since=schedule[t//20-1] if t else [0,-1]
                        since=int(since) if since>=0 else None
                        if veto.step(t,(x,y),bool(blocked),since) and first is None:first=t
                    eye=None
                    if n<len(eyes) and eyes[n,0]==t:
                        eye=fixture.decode(eyes[n,1:],'pair',points[n]);n+=1
                    if gate.step(t,hdr,eye) and other is None:other=t
                require(t>=end,'truncated')
                out.append(dict(site=r['site'],model=r['model'],method=row['method'],peak_mm=amp,limit=end,
                    position_veto=other,constant_veto=first,detected=int(first is not None or other is not None)))
    return out

def run(base,src,dest):
    require(sha(base/'SHA256SUMS')==trials.PRIOR,'prior')
    s=shadow(base);j=jitter(src)
    dest.mkdir()
    csv_out(dest/'正常窗口.csv',s);csv_out(dest/'抖动.csv',j)
    for k in range(2,7):
        v=[r for r in s if r['digits']==k]
        print(k,len(v),sum(a['release'] is not None for a in v),sum(a['blocked'] for a in v),
           sum(a['blocked']*a['prior'] for a in v),[a['site'] for a in v if a['blocked']][:6])
    print(Counter((r['method'],r['peak_mm'],r['detected']) for r in j))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
