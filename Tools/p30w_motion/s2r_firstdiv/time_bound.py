"""Timing-only uncertainty of held MIT and direct evidence for wheel hold observations."""
from pathlib import Path
import numpy as np
from .time_math import MS,check,valid,detected

def envelope(t,x,q,d):
    """Componentwise bound on any ordered re-stamping within d. Inclusive sample hold."""
    check(valid(t) and valid(q) and x.ndim==2 and len(x)==len(t) and np.isfinite(x).all() and
          d>=0 and t[0]<=q[0]-d and t[-1]>=q[-1]+d,'support')
    ix=t.searchsorted(q,'right')-1
    lo=t.searchsorted(q-d,'right')-1
    hi=t.searchsorted(q+d,'right')-1
    limit=np.zeros_like(x[ix])
    for k in range(max(hi-lo)+1):
        limit=np.maximum(limit,abs(x[np.minimum(lo+k,hi)]-x[ix]))
    return limit

def admissible(t,x,a,b,df,d):
    """Union of closed integer lags satisfying the incremental law at both samples."""
    check(t[0]<a-d and a<b<=t[-1] and d>=0,'support')
    cuts=np.unique(np.r_[0,d+1,*(z-t[t.searchsorted(z-d):t.searchsorted(z,'right')] for z in (a,b))])
    p=t.searchsorted(a-cuts[:-1])-1
    i=t.searchsorted(b-cuts[:-1])-1
    valid_pairs=np.max(abs(df+x[i]-x[p]),axis=1)<=1.e-9
    edge=np.diff(np.r_[False,valid_pairs,False].astype(int))
    return [(int(cuts[i]),int(cuts[j]-1)) for i,j in zip(np.where(edge==1)[0],np.where(edge==-1)[0])]

def residual(upper,err):
    return None if err is None else max(err-upper,0.)

def maximum(ranges):
    """Largest simultaneous match for a single integer lag over all pairs."""
    from collections import Counter
    changes=Counter()
    for row in ranges:
        for a,b in row:
            changes[a]+=1
            changes[b+1]-=1
    if not changes:return 0,''
    keys=sorted(k for k in changes if changes[k])
    n=np.cumsum([changes[k] for k in keys])
    return int(max(n)),'|'.join(f'[{keys[i]},{keys[i+1]-1}]' for i in np.flatnonzero(n==n.max()))

def holds(name,r,s,out):
    from s2r_contact.policy import prior
    check(prior.CFG['cutoff_kp']==1.,'hold gain')
    feasible=[[] for _ in range(5)]
    t,m=r['raw_target_send_ns'],r['raw_target']
    jt,x=r['send_ns'],r['q'][:,3::4]
    check(valid(jt) and np.isfinite(x).all(),'feedback')
    kd=m[:,3,4]
    hit=detected(m)['ff']
    ids=np.flatnonzero(hit|np.r_[False,kd[:-1]!=kd[1:]])
    a,b=int(s['on'])-120*MS,int(s['off'])+400*MS
    ref=t.searchsorted(int(s['start']))
    for p,i in zip(ids,ids[1:]):
        if not (a<=t[i]<b and hit[i] and kd[p]==kd[i]==5):continue
        check((kd[p:i+1]==5).all() and (m[p:i+1,3::4,3]==0).all(),'anchor')
        ok=admissible(jt,x,t[p],t[i],m[i,3::4,2]-m[p,3::4,2],6*MS)
        feasible[(i-ref)%5].append(ok)
        out['轮位'].append(dict(clip=name,prev=t[p],mit=t[i],packets=i-p,slot=(i-ref)%5,
            ranges='|'.join(f'[{lo},{hi}]' for lo,hi in ok),possible=int(bool(ok)),
            **{'lag'+str(k):int(any(lo<=k*1000<=hi for lo,hi in ok)) for k in (0,500,1000,1450,1500,2000,3000,4000,5000,6000)}))
    for slot in range(5):
        rows=[v for v in out['轮位'] if v['clip']==name and v['slot']==slot]
        if rows or slot==0:
            best,intervals=maximum(feasible[slot])
            out['轮位匹配'].append(dict(clip=name,slot=slot,n=len(rows),best=best,regions=intervals,**{k:sum(r[k] for r in rows) for k in
                ('possible','lag0','lag500','lag1000','lag1450','lag1500','lag2000','lag3000','lag4000','lag5000','lag6000')}))
    for key,seq in [('MIT',t),('joint',jt),('IMU',r['raw_imu_send_ns'])]:
        series=seq[seq.searchsorted(a):seq.searchsorted(b)]
        check(valid(series),'clock support')
        dt=np.diff(series)
        nominal=5*MS if key=='IMU' else 2*MS
        ix=int(np.argmax(abs(dt-nominal)))
        k=ix+1
        phase=series-series[0]-nominal*np.arange(len(series))
        n=max(1,100*MS//nominal)
        jump=np.median(phase[k+2:k+2+n])-np.median(phase[max(k-2-n,0):k-2]) if n+2<=k<=len(phase)-2-n else None
        out['局部'].append(dict(clip=name,channel=key,packets=len(series),min_ns=dt.min(),max_ns=dt.max(),
            median_ns=np.median(dt),nominal_ns=nominal,prior=series[ix],at=series[k],ns=dt[ix],
            phase_delta_ns=jump))

def errors(name,r,s,base,out):
    from s2r_hipphase.plant_run import AXES
    from s2r_hipphase.plant_math import arm_tape,STEP
    from s2r_rebound.real_run import digest
    perm=[list(r['joint_names']).index(n) for n in AXES]
    t,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    it=r['raw_imu_send_ns']
    b=int(it[it.searchsorted(int(s['start']))])
    end=(int(s['stop'])-b)//MS
    grid=b+np.arange(2*end)*STEP
    raw=arm_tape('record',b,grid,t,u,None,None)
    for axis,values,q in [('hip_q',u[:,:4,0],grid-4*MS),('wheel_v',u[:,12:,1],grid)]:
        ix=t.searchsorted(q,'right')-1
        np.testing.assert_array_equal(values[ix],raw[:,:4,0] if axis=='hip_q' else raw[:,12:,1])
        for arm,d in [('recorded',round(float(s['max_skew_us'])*1000))]+[('probe',int(x*MS)) for x in (.5,1.5,2,5,10,20)]:
            z=envelope(t,values,q,d)
            for ms in sorted({120,480,end}):
                if ms>end:continue
                key=name,ms
                src=base.get(key)
                h=digest(raw[:2*ms])
                if src:check(h==src['raw'],'prior values')
                e=float(src[axis]) if src else None
                lim=float(np.sqrt(np.mean(z[:2*ms]**2)))
                out['界限'].append(dict(clip=name,kind=axis,b=b,ms=ms,radius=arm,d_ns=d,upper=lim,error=e,
                    floor=residual(lim,e),raw=h,prior_pred=src['pred'] if src else None))

def run(dest):
    from .time_grid import get_cases,B,table,write,read,sha
    import json
    out={n:[] for n in ('轮位','轮位匹配','局部','界限')}
    files={}
    old=B/'同起点/输出.csv'
    base={(x['clip'],int(x['ms'])):x for x in read(old)}
    doc={s['clip']:s for s in read(dest/'时序.csv')}
    for group,r,spans,first,idx in get_cases(files):
        for name,_,_ in spans:
            errors(name,r,doc[name],base,out)
            holds(name,r,doc[name],out)
            print(name,flush=True)
    check(files==json.loads((dest/'时钟.json').read_text())['inputs'],'same inputs')
    for key,rows in out.items():table(dest/(key+'.csv'),rows)
    write(dest/'边界.json',dict(source=sha(Path(__file__)),prior=sha(old),rows={k:len(v) for k,v in out.items()}))

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
