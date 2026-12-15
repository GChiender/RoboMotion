"""Post-lock diagnostics only. Do not change event identities, calibration or fit parameters."""
import sys
from pathlib import Path
import numpy as np
from .optic import table,offline,f
from .optic_lock import read,laps
from .optic_score import references,validate,group


def bias(fn,t0,t1,target,offset=0):
    return fn(t1+offset)-fn(t0+offset)-target


def first(v,threshold):
    return next((i for i in range(len(v)-4) if max(abs(x) for x in v[i:i+5])<threshold),None)


def endpoint(total_px,loop_px,n,scale,sign):
    return 360*(sign*n+(total_px-sign*loop_px)/scale)


def stress(out,runs,times,flows):
    win={(r['event'],r['camera']):r for r in read(out/'纯视觉长转.csv')}
    ok={}
    for r in read(out/'回环候选.csv'):
        e,c=r['event'],r['camera']
        unit=float(win[e,c]['px_per_turn'])
        if r['agree']=='1':ok[e,r['i'],laps(float(r['pixels']),unit),c]=r
    res=[];sums=[];stop=[]
    for ev in read(out/'双路回环.csv'):
        e,k,i=ev['event'],int(ev['turns']),ev['i']
        g=group(e)
        z=dict(group=g,event=e,turns=k,i=i)
        shoulder=[]
        lo,hi=int(ev['start_ns']),int(ev['return_ns'])
        for c in f.CAMS:
            r=ok[e,i,k,c]
            p=win[e,c]
            unit=float(p['px_per_turn'])
            shoulder.append(endpoint(float(p['degree'])*unit/360,float(r['pixels']),k,unit,int(ev['sign'])))
            for key,fn in runs[g].items():
                z[key+'_'+c]=bias(fn,int(r['start_ns']),int(r['return_ns']),int(ev['degree']))
        z['anchor_total_deg']=np.mean(shoulder)
        for key,fn in runs[g].items():
            for offset in [-100,0,100]:
                z[key+'_shift_'+str(offset)]=bias(fn,lo,hi,int(ev['degree']),offset*1_000_000)
        res.append(z)
    table(out/'时钟敏感度.csv',res)
    for e,k in sorted({(r['event'],r['turns']) for r in res}):
        members=[r for r in res if r['event']==e and r['turns']==k]
        keys=list(members[0])[4:]
        d=dict(group=group(e),event=e,turns=k,n=len(members))
        for key in keys:d[key]=np.median([r[key] for r in members])
        d['anchor_min_deg']=min(r['anchor_total_deg'] for r in members)
        d['anchor_max_deg']=max(r['anchor_total_deg'] for r in members)
        sums.append(d)
    table(out/'敏感度汇总.csv',sums)
    clock=(times['video0']+times['video2'])//2
    for e in sorted({k[0] for k in win}):
        g=group(e)
        limit=int(win[e,'video0']['rest_limit'])
        b=int(win[e,'video0']['last'])
        unit=np.mean([float(win[e,c]['px_per_turn']) for c in f.CAMS])
        for thresh in [.5,1.,1.5,2.]:
            z=dict(group=g,event=e,threshold_px=thresh)
            for c in f.CAMS:
                j=first(flows[c][b+1:limit],thresh)
                z[c]=(times[c][b+j]-clock[b])/1e6 if j is not None else None
            z['both']=max(z[c] for c in f.CAMS) if all(z[c] is not None for c in f.CAMS) else None
            for key,fn in runs[g].items():
                a=[]
                for t in clock[b:limit]:
                    try:a.append(fn(t))
                    except ValueError:break
                j=first(np.diff(a)*unit/360,thresh)
                z[key]=(clock[b+j]-clock[b])/1e6 if j is not None else None
            stop.append(z)
    table(out/'停转敏感度.csv',stop)
    return len(res),len(sums),len(stop)


if __name__=='__main__':
    offline()
    root=Path(sys.argv[1])
    validate(root)
    print(stress(root,*references(root,check_only=True)))
