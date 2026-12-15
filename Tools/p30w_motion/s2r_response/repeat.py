"""Compare held leg feedback with diagnostic alternatives at exact firmware policy ticks."""
from pathlib import Path
import sys,csv
import numpy as np
from s2r_pivot.free import DEV,CHECK,source,MS,require,sha
from s2r_passage.ground_raw import D,FILES,INPUT,PINS
from s2r_sweep.clock_review import table
from s2r_contact import policy_clock,policy_forecast as pf,policy
from s2r_cycle import policy_rebuild as prior
from .context import HERE,write
ARMS=('raw','advance','bridge')

def triples(mask):
    edges=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    start=np.flatnonzero(edges==1)
    end=np.flatnonzero(edges==-1)
    return start[end-start==3]

def adjust(q,v,t,at,h,kind):
    require(kind in ARMS and (at>=h).all() and (h>=0).all() and (h<=3).all(),'history')
    x,y=q[at].copy(),v[at].copy()
    if kind=='raw':return x,y
    affected=h>0
    a=at[affected]-h[affected]
    dt=(t[at[affected]]-t[a])[:,None]
    if kind=='advance':
        x[affected]=q[a]+dt*1e-9*v[a]
    else:
        ratio=dt/(t[a+4]-t[a])[:,None]
        x[affected]=q[a]+ratio*(q[a+4]-q[a])
        y[affected]=v[a]+ratio*(v[a+4]-v[a])
    return x,y

def periods(key,r,g):
    file=D/'备份/全场母源.npz' if key=='D12' else INPUT/(FILES[key]+'.npz')
    require(sha(file)==PINS[file],'pinned archive')
    t=r['send_ns']
    lo,hi=t.searchsorted(g['t'][[0,-1]])
    sl=slice(lo-1401,hi)
    require(lo>=1401,'prefix')
    leg=np.arange(16)%4!=3
    with np.load(file) as z:
        same=np.logical_and.reduce([np.diff(z[k][sl],axis=0)==0 for k in ('q','dq','tau')])
    events=triples(same[:,leg].all(1))+lo-1400
    inside=events[events>=lo]
    past=events[events+3<lo]
    require(len(past)>=2 and np.all(np.diff(past)==256),'unverified prefix')
    forecast=np.arange(past[-1]+256,hi-2,256)
    np.testing.assert_array_equal(forecast,inside)
    require(np.diff(t[lo-1401:hi]).max()<=4*MS,'state gap')
    h=np.zeros(len(t),dtype=int)
    for a in events:h[a:a+3]=np.arange(1,4)
    return lo,hi,h,inside,past

def policy_ticks(key,raw,g):
    t=raw['send_ns']
    lo,hi,h,trips,past=periods(key,raw,g)
    tx=raw['raw_target_send_ns']
    target=raw['raw_target']
    a,b=tx.searchsorted(g['t'][[0,-1]])
    uids=prior.ticks(target[a-60:b])+a-60
    event=tx[uids]
    require((np.diff(uids)%5==0).all() and np.all(np.diff(uids)<=10),'ticks')
    update=np.arange(uids[0],uids[-1]+1,5)
    cmd=dict(cmd=raw['cmd'],cmd_board_ns=raw['cmd_t'])
    pre=tx[update[0]]-np.arange(300,0,-1)*10*MS
    shaped=pf.shape(cmd,np.r_[pre,tx[update]],1450,'sync')[300:][(uids-uids[0])//5]
    engine=prior.Driver('zero')
    axes=engine.walk.names
    order=[list(raw['joint_names']).index(n) for n in axes]
    u=target[uids][:,order,:6]
    walk=u[:,12,4]==3
    j=prior.prior(t,event,0,6*MS)
    k=prior.prior(raw['raw_imu_send_ns'],event,1,16*MS)
    imu=raw['raw_imu'][k]
    from s2r_sweep.seeded import direction
    real=pf.Inputs(imu[:,3:6],-direction(imu[:,6:10]),raw['q'][j][:,order],raw['dq'][j][:,order],target[uids-1][:,order,:6])
    sel=event>=g['t'][0]
    results=[]
    for name in ARMS:
        q,v=adjust(raw['q'][:,order[:12]],raw['dq'][:,order[:12]],t,j,h[j],name)
        sensor=real._replace(q=np.c_[q,real.q[:,12:]],dq=np.c_[v,real.dq[:,12:]])
        z=pf.predict(sensor,walk,shaped,np.ones(len(walk),bool))
        results.append(prior.active(z))
    length=max(engine.walk._length,engine.stand._length)
    direct=h[j]>0
    near=np.convolve(direct.astype(int),np.ones(length,dtype=int))[:len(j)]>0
    mode=np.select([direct,near],['direct','history'],'other')
    predicted=np.array(results)[:,sel]
    ref=prior.active(u[sel])
    return dict(event=event[sel],jt=t[j[sel]],imu=raw['raw_imu_send_ns'][k[sel]],walk=walk[sel],
        axes=axes,hold=h[j[sel]],step=mode[sel],nstack=length,at=j[sel],lo=lo,hi=hi,trips=trips,past=past,
        stamps=t[trips],raw=ref,pred=predicted,arms=ARMS)

def report(dest):
    dest.mkdir()
    policy_clock.WORK=HERE
    rows=[];events=[]
    for keys in (DEV,CHECK):
        for key,raw,args,_ in source(keys):
            z=policy_ticks(key,raw,args)
            f=dest/(key+'.npz')
            with f.open('xb') as fp:np.savez_compressed(fp,**z)
            h=sha(f)
            for a,trip in enumerate(z['trips']):
                ix=np.flatnonzero((z['at']>=trip)&(z['at']<trip+3))
                require(len(ix)<=1,'sample cadence')
                events.append(dict(series=key,packet=trip-z['lo'],time_ns=z['stamps'][a],policy_event=int(z['event'][ix[0]]) if len(ix) else None,
                    held=int(z['hold'][ix[0]]) if len(ix) else 0,phase=int((trip-z['lo'])%256),prefix_count=len(z['past'])))
            for m in ('direct','history','other','all'):
                mask=z['step']==m if m!='all' else np.ones(len(z['step']),bool)
                if not mask.any():continue
                for j,arm in enumerate(ARMS):
                    delta=z['pred'][j,mask]-z['raw'][mask]
                    same=(abs(delta[:,:12]).max(1)<=1e-6)&(abs(delta[:,12:]).max(1)<=1e-5)
                    rows.append(dict(series=key,step=m,arm=arm,n=len(delta),exact=same.sum(),walking=z['walk'][mask].sum(),
                        different=(z['pred'][j,mask]!=z['pred'][0,mask]).any(1).sum(),
                        leg=np.mean(delta[:,:12]**2)**.5,wheel=np.mean(delta[:,12:]**2)**.5,source='保持/'+f.name,digest=h))
            print(key,len(z['trips']),sum(z['hold']>0),[(r['arm'],r['n'],r['exact']) for r in rows if r['series']==key and r['step']=='direct'])
    table(dest,'策略',rows)
    table(dest,'时点',events)
    write(dest/'设计.json',dict(plan=sha(HERE/'保持计划.md'),code=sha(Path(__file__)),models=prior.HASHES,device=False))

if __name__=='__main__':report(Path(sys.argv[1]))
