"""Shared-clock consistency check. Positive offsets match a later velocity to an earlier position."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from s2r_rgb.inputs import require,MS
from s2r_jointloop.phase import TRAIN,TEST
from s2r_initial.state import source
from s2r_traction.speed import rotate
from s2r_contact.catalog import read,csv_out,write,load,sha
FAMILIES=['hip','thigh','calf','wheel','rp','yaw']
GRID=tuple(range(-10,11))
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_settle/feedback/plan.md'

def integ(t,v,q):
    require(np.all(np.diff(t)>0) and len(t)==len(v) and np.isfinite(v).all()
            and np.all(q>=t[0]) and np.all(q<=t[-1]),'out of support')
    i=np.minimum(t.searchsorted(q,'right')-1,len(t)-2)
    h=np.diff(t)[:,None]
    base=np.vstack([np.zeros(v.shape[1]),np.cumsum(.5*h*(v[1:]+v[:-1]),axis=0)])
    dx=(q-t[i])[:,None]
    return base[i]+dx*(v[i]+.5*dx*((v[i+1]-v[i])/h[i]))

def lograte(m,n,d):
    r=m.transpose(0,2,1)@n
    x=(r-r.transpose(0,2,1))[:,[2,0,1],[1,2,0]]*.5
    a=np.arctan2(np.linalg.norm(x,axis=1),.5*(r.trace(axis1=1,axis2=2)-1))
    require(np.max(a)<.5 and np.min(d)>0,'large increment')
    return x/(np.sinc(a/np.pi)*d)[:,None]

def eligible(q,n):
    valid=np.isfinite(q)&(np.abs(q)<12.49)
    return np.lib.stride_tricks.sliding_window_view(valid,n+1,axis=0).all(axis=2)

def best(curves):
    require(set(curves)==set(TRAIN),'training groups only')
    require(all(set(curves[n])==set(curves[TRAIN[0]]) for n in TRAIN),'missing candidates')
    return min(curves[TRAIN[0]],key=lambda k:(np.mean([curves[n][k] for n in TRAIN]),abs(k),k))

def stream(raw,b,key,n):
    start,end=b['board'][[0,-1]]
    t=raw[key+'_board_ns']
    a,c=t.searchsorted([start,end])
    tt=(t[a:c]-start)*1.e-9
    imu=key=='imu'
    require(np.diff(tt).min()>0 and np.diff(tt).max()<(.010 if imu else .004),'time gap')
    s=raw[key][a:c]
    v=s[:,3:6] if imu else s[:,:,1]
    dt=tt[n:]-tt[:-n]
    if imu:
        rot=rotate(s[:,6:10])
        y=lograte(rot[:-n],rot[n:],dt)
        mask=np.ones(y.shape,dtype=bool)
    else:
        y=(s[n:,:,0]-s[:-n,:,0])/dt[:,None]
        mask=eligible(s[:,:,0],n)
    mask&=((tt[:-n]-tt[0]>=.005)&(tt[-1]-tt[n:]>=.005))[:,None]
    names=['gx','gy','gz'] if imu else raw['joint_names']
    group=['rp','rp','yaw'] if imu else FAMILIES[:4]*4
    for lag in GRID:
        q=tt+lag*.0005
        pred=integ(tt,v,np.clip(q,tt[0],tt[-1]))
        vel=(pred[n:]-pred[:-n])/dt[:,None]
        for i,axis in enumerate(names):
            l=mask[:,i];count=int(l.sum())
            e=vel[l,i]-y[l,i]
            yield dict(axis=str(axis),family=group[i],lag=lag,ms=lag/2,n=count,invalid=int(len(l)-count),
                 duration_ms=float(dt[l].mean()*1000) if count else None,
                 rmse=float(np.mean(e**2)**.5) if count else None,bias=float(e.mean()) if count else None,
                 signal=float(np.std(y[l,i])) if count else None)

def score(rows,dev):
    require(tuple(dev)==TRAIN,'development only')
    select={};main=[r for r in rows if r['scale']==20 and r['n']>=100]
    for group in FAMILIES:
        curves={}
        for name in dev:
            agg={}
            for k in GRID:
                arr=[r['rmse']**2 for r in main if r['source']==name and r['family']==group and r['lag']==k]
                if not arr:break
                agg[k]=float(np.mean(arr))
            if len(agg)!=len(GRID) or not agg[0]:break
            curves[name]={k:v/agg[0] for k,v in agg.items()}
        select[group]=best(curves) if len(curves)==len(dev) else 0
    return select

def run(inputs,folder,phase):
    train=phase=='train'
    require(train or phase=='review','phase')
    if train:
        folder.mkdir()
    else:
        frozen=load(folder/'frozen.json')
        require(frozen['code']==sha(Path(__file__)) and frozen['plan']==sha(PLAN) and
               frozen['search']==sha(folder/'开发搜索.csv'),'lock')
    cases=TRAIN if train else TEST
    rows=[]
    for name in cases:
        raw,b=source(inputs,name)
        for key,step in [('state',2),('imu',5)]:
            for width in (10,20,40):
                rows.extend(dict(source=name,scale=width,**r) for r in stream(raw,b,key,width//step))
    label='开发' if train else '复验'
    file=folder/(label+'搜索.csv')
    csv_out(file,rows)
    if train:
        chosen=score(rows,cases)
        write(folder/'frozen.json',dict(code=sha(Path(__file__)),plan=sha(PLAN),search=sha(file),lag_ticks=chosen,
             primary_ms=20,step_ms=.5,dev=TRAIN,review=TEST))
    else:chosen=frozen['lag_ticks']
    groups=defaultdict(dict)
    for r in rows:groups[r['source'],r['scale'],r['family'],r['axis']][r['lag']]=r
    summary=[]
    for (n,w,g,a),pairs in groups.items():
        old=pairs[0];new=pairs[chosen[g]]
        preferred=min(GRID,key=lambda k:(pairs[k]['rmse'],abs(k))) if old['n']>=100 else None
        summary.append(dict(source=n,scale=w,family=g,axis=a,n=old['n'],invalid=old['invalid'],signal=old['signal'],
               lag_ms=chosen[g]/2,best_ms=preferred/2 if preferred is not None else None,
               old=old['rmse'],new=new['rmse'],old_bias=old['bias'],new_bias=new['bias']))
    csv_out(folder/(label+'选定.csv'),summary)
    print(phase,chosen,len(rows),len(summary))
    for group in FAMILIES:
        z=[r for r in summary if r['scale']==20 and r['family']==group and r['n']>=100]
        print(group,len(z),sum(x['new']<x['old'] for x in z),[round(np.mean([x[k] for x in z]),5) for k in ('old','new')])

if __name__=='__main__':
    *paths,h,phase=sys.argv[1:]
    run(tuple(map(Path,paths)),Path(h),phase)
